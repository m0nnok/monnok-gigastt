//! Offline speaker labelling for a known number of speakers.
//!
//! polyvoice's `OfflineDiarizer` clusters greedily: every 1.5 s window of the
//! file — silence, ringback and hold music included — is assigned once to the
//! nearest running centroid, or opens a new speaker when cosine similarity is
//! below 0.4. Decisions are never revisited and the centroids drift, so an
//! 8 kHz phone call between two people came back with 13–14 "speakers".
//!
//! When the number of speakers is known (a phone call has two), this module
//! replaces it on the file path:
//!
//! 1. [`speech_regions`] — an energy VAD whose threshold follows the
//!    recording's own noise floor, joined with the recognised words, so pauses
//!    and line noise are never embedded and a quiet speaker is not lost;
//! 2. [`analysis_windows`] — 3 s windows inside each region; a short burst is
//!    one window of its own length, not zero-padded, because the embedder
//!    normalises features over its whole input and padding shifts that mean;
//! 3. [`center_embeddings`] — the recording's mean embedding is subtracted:
//!    both parties of a phone call share the line and codec, and on raw
//!    embeddings that shared part outweighs the difference between the voices;
//! 4. [`cluster_fixed`] — average-linkage agglomerative clustering cut where
//!    exactly `k` large clusters exist. Small clusters (a recorded greeting,
//!    hold music, noise) join the nearest large one, then a few k-means passes
//!    settle the borders;
//! 5. [`smooth_labels`] — Viterbi over the windows: a switch inside continuous
//!    speech is penalised, a switch across a pause is free, so turns change at
//!    pauses and a monologue is not cut into pieces;
//! 6. [`label_words`] — every word takes the label of the nearest window, so
//!    no word is left without a speaker.
//!
//! The choices were measured on telephone calls (8 kHz) against a manual
//! operator/client markup: 1.5 s windows without centring sent one slot to
//! the recorded greeting and merged the two people (82.9 % of words right on
//! one call); centring fixed that, and 3 s windows with smoothing stopped a
//! long monologue from being split every few seconds.
//!
//! Nothing here touches a model: the embedder is a closure, which is what lets
//! the tests run the whole pipeline on synthetic signals.

use std::cmp::Ordering;
use std::collections::HashMap;

/// Speakers in a two-party phone call — the default of this build.
pub const DEFAULT_NUM_SPEAKERS: usize = 2;
/// Upper bound on the configured number of speakers.
pub const MAX_NUM_SPEAKERS: usize = 16;

/// Analysis window and hop. A 1.5 s embedding of 8 kHz telephone speech is
/// too noisy: it split one speaker's monologue between both labels.
const WINDOW_S: f64 = 3.0;
const HOP_S: f64 = 1.5;
/// Speech shorter than this gets no window of its own; its words take the
/// nearest window's label.
const MIN_REGION_S: f64 = 0.3;
/// Windows at least this long define the recording's mean embedding.
const MIN_RELIABLE_S: f64 = 1.0;
/// Viterbi cost, in cosine-similarity units, of switching speaker between two
/// overlapping windows (continuous speech). Across a pause switching is free.
const SWITCH_PENALTY: f32 = 0.5;
/// Pauses shorter than this do not split a speech region.
const MIN_SILENCE_S: f64 = 0.25;

/// Energy VAD: 20 ms frames, speech is `VAD_MARGIN_DB` above the noise floor
/// (the `VAD_FLOOR_QUANTILE` of frame energies), never below the absolute
/// minimum — digital silence would otherwise make every hiss "speech".
const VAD_FRAME_S: f64 = 0.02;
const VAD_FLOOR_QUANTILE: f64 = 0.1;
const VAD_MARGIN_DB: f64 = 10.0;
const VAD_MIN_THRESHOLD_DB: f64 = -55.0;

/// The recogniser emits a word's tokens with a delay, so a word's own timing
/// sits late in its sound. Its region reaches this far back and forward.
const WORD_LEAD_S: f64 = 0.3;
const WORD_TAIL_S: f64 = 0.1;

/// A cluster is "large" from this share of the clustered windows (at least
/// two windows): less is a greeting, hold music or noise, not a party of the
/// call.
const MIN_CLUSTER_FRACTION: f64 = 0.05;
/// Agglomerative clustering keeps an `m²/2` similarity matrix; above this many
/// windows it runs on an even subsample (an hour of speech is ~4800 windows).
const MAX_CLUSTERED: usize = 3000;
/// k-means passes after the cut.
const REFINE_ITERATIONS: usize = 10;

/// A time interval in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub start: f64,
    pub end: f64,
}

impl Span {
    pub fn new(start: f64, end: f64) -> Self {
        Self { start, end }
    }

    pub fn duration(&self) -> f64 {
        (self.end - self.start).max(0.0)
    }

    pub fn center(&self) -> f64 {
        (self.start + self.end) / 2.0
    }
}

/// An analysis window. Only `reliable` windows steer the clustering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    pub span: Span,
    pub reliable: bool,
}

/// Returned by the embedder to abort [`diarize`] (inference budget spent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stop;

/// What [`diarize`] produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// Speaker of every word, numbered by first appearance (first to speak is 0).
    pub labels: Vec<u32>,
    /// Distinct speakers among the words.
    pub num_speakers: usize,
    /// Speech regions found.
    pub regions: usize,
    /// Windows embedded.
    pub windows: usize,
    /// Windows the clustering ran on.
    pub clustered: usize,
}

/// Clusters of [`cluster_fixed`]: a label per input and the label centroids.
#[derive(Debug, Clone, PartialEq)]
pub struct Clustering {
    pub labels: Vec<usize>,
    pub centroids: Vec<Vec<f32>>,
}

/// `GIGASTT_DIARIZATION_NUM_SPEAKERS`: a positive number fixes the count
/// (capped at [`MAX_NUM_SPEAKERS`]), `0` keeps polyvoice's automatic
/// threshold clustering, anything unparsable falls back to the default.
pub fn parse_num_speakers(value: Option<&str>) -> usize {
    match value
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(n) => n.min(MAX_NUM_SPEAKERS),
        None => DEFAULT_NUM_SPEAKERS,
    }
}

/// Label every word with one of `k` speakers.
///
/// `embed` turns a slice of `samples` into a speaker embedding: `Ok(None)`
/// skips a window it cannot use, `Err(Stop)` aborts the whole run. Returns
/// `Ok(None)` when there is nothing to label (no words, no speech, no usable
/// window).
pub fn diarize<F>(
    samples: &[f32],
    sample_rate: u32,
    words: &[Span],
    k: usize,
    mut embed: F,
) -> Result<Option<Outcome>, Stop>
where
    F: FnMut(&[f32]) -> Result<Option<Vec<f32>>, Stop>,
{
    if words.is_empty() || samples.is_empty() || k == 0 {
        return Ok(None);
    }
    let sr = f64::from(sample_rate.max(1));
    let regions = speech_regions(samples, sample_rate, words);

    let mut windows = Vec::new();
    let mut embeddings: Vec<Vec<f32>> = Vec::new();
    for window in analysis_windows(&regions) {
        let from = ((window.span.start * sr) as usize).min(samples.len());
        let to = ((window.span.end * sr).ceil() as usize).min(samples.len());
        if to <= from {
            continue;
        }
        if let Some(embedding) = embed(&samples[from..to])? {
            windows.push(window);
            embeddings.push(embedding);
        }
    }
    if windows.is_empty() {
        return Ok(None);
    }

    let centered = center_embeddings(&embeddings, &windows);
    let clustering = cluster_fixed(&centered, k);
    let spans: Vec<Span> = windows.iter().map(|w| w.span).collect();
    let window_labels = smooth_labels(
        &centered,
        &spans,
        &clustering.labels,
        clustering.centroids.len(),
        SWITCH_PENALTY,
    );

    let raw = label_words(words, &spans, &window_labels);
    let labels = renumber_by_appearance(&raw);
    let num_speakers = labels.iter().copied().max().map_or(0, |m| m as usize + 1);
    Ok(Some(Outcome {
        labels,
        num_speakers,
        regions: regions.len(),
        windows: windows.len(),
        clustered: centered.len(),
    }))
}

/// Subtract the recording's mean embedding and re-normalise. On one phone
/// line both parties share the channel and codec, which dominates raw speaker
/// embeddings; the mean carries that common part, so removing it leaves the
/// difference between the voices. Windows of at least [`MIN_RELIABLE_S`]
/// define the mean (all of them when there are none).
pub fn center_embeddings(embeddings: &[Vec<f32>], windows: &[Window]) -> Vec<Vec<f32>> {
    let normed: Vec<Vec<f32>> = embeddings.iter().map(|e| normalized(e)).collect();
    let dim = normed.first().map_or(0, Vec::len);
    let reliable: Vec<usize> = (0..normed.len())
        .filter(|&i| windows.get(i).is_some_and(|w| w.reliable))
        .collect();
    let basis: Vec<usize> = if reliable.is_empty() {
        (0..normed.len()).collect()
    } else {
        reliable
    };
    let mut mean = vec![0.0f32; dim];
    for &i in &basis {
        for (m, x) in mean.iter_mut().zip(&normed[i]) {
            *m += x;
        }
    }
    let count = basis.len().max(1) as f32;
    normed
        .iter()
        .map(|e| {
            let shifted: Vec<f32> = e.iter().zip(&mean).map(|(x, m)| x - m / count).collect();
            normalized(&shifted)
        })
        .collect()
}

/// Viterbi over the windows in time order (`spans` sorted by start): each
/// window scores its cosine similarity to a speaker's centroid; staying with a
/// speaker is free, switching between two overlapping windows (continuous
/// speech) costs `penalty`, switching across a pause costs nothing. A lone
/// window that merely leans towards the other voice no longer flips a sentence.
pub fn smooth_labels(
    embeddings: &[Vec<f32>],
    spans: &[Span],
    labels: &[usize],
    k: usize,
    penalty: f32,
) -> Vec<usize> {
    let n = labels.len().min(embeddings.len()).min(spans.len());
    if n == 0 || k < 2 {
        return labels.to_vec();
    }
    let normed: Vec<Vec<f32>> = embeddings.iter().map(|e| normalized(e)).collect();
    let centroids: Vec<Vec<f32>> = (0..k)
        .map(|c| {
            let members: Vec<usize> = (0..n).filter(|&i| labels[i] == c).collect();
            centroid(&normed, &members)
        })
        .collect();

    let mut score: Vec<f32> = centroids.iter().map(|c| dot(&normed[0], c)).collect();
    let mut back = vec![vec![0usize; k]; n];
    for i in 1..n {
        let continuous = spans[i].start <= spans[i - 1].end + 1e-6;
        let cost = if continuous { penalty } else { 0.0 };
        let mut next = vec![0.0f32; k];
        for (c, cent) in centroids.iter().enumerate() {
            let mut best = c;
            let mut best_score = score[c];
            for (p, &s) in score.iter().enumerate() {
                if p != c && s - cost > best_score {
                    best_score = s - cost;
                    best = p;
                }
            }
            back[i][c] = best;
            next[c] = best_score + dot(&normed[i], cent);
        }
        score = next;
    }
    let mut path = vec![0usize; n];
    path[n - 1] = (0..k)
        .max_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap_or(Ordering::Equal))
        .unwrap_or(0);
    for i in (1..n).rev() {
        path[i - 1] = back[i][path[i]];
    }
    path
}

/// Speech regions: frames above the recording's noise floor, joined with the
/// spans of the recognised words (a quiet party may sit below the energy
/// threshold, but the recogniser heard it), pauses shorter than
/// [`MIN_SILENCE_S`] bridged, bursts shorter than [`MIN_REGION_S`] dropped.
pub fn speech_regions(samples: &[f32], sample_rate: u32, words: &[Span]) -> Vec<Span> {
    let sr = f64::from(sample_rate.max(1));
    let audio_s = samples.len() as f64 / sr;
    let frame = ((VAD_FRAME_S * sr).round() as usize).max(1);
    let frame_s = frame as f64 / sr;

    let energies: Vec<f64> = samples
        .chunks(frame)
        .map(|chunk| {
            let power = chunk
                .iter()
                .map(|&x| {
                    let x = if x.is_finite() { f64::from(x) } else { 0.0 };
                    x * x
                })
                .sum::<f64>()
                / chunk.len() as f64;
            10.0 * (power + 1e-12).log10()
        })
        .collect();

    let mut spans = Vec::new();
    if !energies.is_empty() {
        let mut sorted = energies.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let floor = sorted[((sorted.len() - 1) as f64 * VAD_FLOOR_QUANTILE) as usize];
        let threshold = (floor + VAD_MARGIN_DB).max(VAD_MIN_THRESHOLD_DB);

        let mut run_start: Option<usize> = None;
        for (i, &energy) in energies.iter().enumerate() {
            match (energy >= threshold, run_start) {
                (true, None) => run_start = Some(i),
                (false, Some(start)) => {
                    spans.push(Span::new(start as f64 * frame_s, i as f64 * frame_s));
                    run_start = None;
                }
                _ => {}
            }
        }
        if let Some(start) = run_start {
            spans.push(Span::new(start as f64 * frame_s, audio_s));
        }
    }

    for word in words {
        if word.start.is_finite() && word.end.is_finite() {
            spans.push(Span::new(
                (word.start - WORD_LEAD_S).max(0.0),
                (word.end + WORD_TAIL_S).min(audio_s),
            ));
        }
    }

    merge_spans(spans, MIN_SILENCE_S)
        .into_iter()
        .filter(|s| s.duration() >= MIN_REGION_S)
        .collect()
}

/// Windows over the regions: [`WINDOW_S`] long every [`HOP_S`], the last one
/// aligned to the region's end; a region shorter than a window is one window.
pub fn analysis_windows(regions: &[Span]) -> Vec<Window> {
    let mut out = Vec::new();
    for region in regions {
        let length = region.duration();
        if length < MIN_REGION_S {
            continue;
        }
        if length <= WINDOW_S {
            out.push(Window {
                span: *region,
                reliable: length >= MIN_RELIABLE_S,
            });
            continue;
        }
        let mut start = region.start;
        loop {
            let end = start + WINDOW_S;
            if end >= region.end - 1e-9 {
                out.push(Window {
                    span: Span::new(region.end - WINDOW_S, region.end),
                    reliable: true,
                });
                break;
            }
            out.push(Window {
                span: Span::new(start, end),
                reliable: true,
            });
            start += HOP_S;
        }
    }
    out
}

/// Cluster embeddings into `k` speakers (fewer only when there are fewer
/// embeddings). Labels index `centroids`; their order carries no meaning.
pub fn cluster_fixed<E: AsRef<[f32]>>(embeddings: &[E], k: usize) -> Clustering {
    let k = k.max(1);
    let normed: Vec<Vec<f32>> = embeddings.iter().map(|e| normalized(e.as_ref())).collect();
    let n = normed.len();
    if n <= k {
        return Clustering {
            labels: (0..n).collect(),
            centroids: normed,
        };
    }

    let step = n.div_ceil(MAX_CLUSTERED);
    let sample: Vec<usize> = (0..n).step_by(step).collect();
    let groups: Vec<Vec<usize>> = if sample.len() <= k {
        sample.iter().map(|&i| vec![i]).collect()
    } else {
        let items: Vec<&[f32]> = sample.iter().map(|&i| normed[i].as_slice()).collect();
        let merges = average_linkage(&items);
        cut_to_k(items.len(), &merges, k)
            .into_iter()
            .map(|group| group.into_iter().map(|p| sample[p]).collect())
            .collect()
    };

    let mut centroids: Vec<Vec<f32>> = groups.iter().map(|g| centroid(&normed, g)).collect();
    let mut labels: Vec<usize> = normed
        .iter()
        .map(|e| nearest_centroid(e, &centroids))
        .collect();
    for _ in 0..REFINE_ITERATIONS {
        let Some(next) = centroids_of(&normed, &labels, centroids.len()) else {
            break;
        };
        centroids = next;
        let relabelled: Vec<usize> = normed
            .iter()
            .map(|e| nearest_centroid(e, &centroids))
            .collect();
        if relabelled == labels {
            break;
        }
        labels = relabelled;
    }
    Clustering { labels, centroids }
}

/// Label of the window whose centre is nearest to each word's centre.
/// `windows` must be ordered by centre and parallel to `labels`; every word
/// gets a label as long as there is at least one window.
pub fn label_words<T: Copy + Default>(words: &[Span], windows: &[Span], labels: &[T]) -> Vec<T> {
    words
        .iter()
        .map(|word| {
            let mid = word.center();
            let i = windows.partition_point(|w| w.center() < mid);
            let mut best: Option<(f64, usize)> = None;
            for j in [i.wrapping_sub(1), i] {
                if let Some(window) = windows.get(j) {
                    let distance = (window.center() - mid).abs();
                    if best.is_none_or(|(d, _)| distance < d) {
                        best = Some((distance, j));
                    }
                }
            }
            best.map_or_else(T::default, |(_, j)| labels[j])
        })
        .collect()
}

/// Renumber labels in order of first appearance: the first to speak is 0.
pub fn renumber_by_appearance(labels: &[usize]) -> Vec<u32> {
    let mut map: HashMap<usize, u32> = HashMap::new();
    labels
        .iter()
        .map(|&label| {
            let next = map.len() as u32;
            *map.entry(label).or_insert(next)
        })
        .collect()
}

/// Speaker of each word from turns of the threshold diarizer: the turn
/// holding the word's centre, else the nearest turn — so no word is left
/// unlabelled when the turns leave gaps.
pub fn nearest_turn_labels(words: &[Span], turns: &[(Span, u32)]) -> Vec<Option<u32>> {
    words
        .iter()
        .map(|word| {
            let mid = word.center();
            turns
                .iter()
                .map(|(span, speaker)| {
                    let distance = if mid < span.start {
                        span.start - mid
                    } else if mid > span.end {
                        mid - span.end
                    } else {
                        0.0
                    };
                    (distance, *speaker)
                })
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal))
                .map(|(_, speaker)| speaker)
        })
        .collect()
}

/// Index of the centroid most similar to an L2-normalised embedding.
pub fn nearest_centroid(embedding: &[f32], centroids: &[Vec<f32>]) -> usize {
    let mut best = 0;
    let mut best_sim = f32::NEG_INFINITY;
    for (i, c) in centroids.iter().enumerate() {
        let sim = dot(embedding, c);
        if sim > best_sim {
            best_sim = sim;
            best = i;
        }
    }
    best
}

fn merge_spans(mut spans: Vec<Span>, max_gap_s: f64) -> Vec<Span> {
    spans.retain(|s| s.end > s.start);
    spans.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(Ordering::Equal));
    let mut out: Vec<Span> = Vec::with_capacity(spans.len());
    for span in spans {
        match out.last_mut() {
            Some(last) if span.start - last.end < max_gap_s => last.end = last.end.max(span.end),
            _ => out.push(span),
        }
    }
    out
}

/// Unit-length copy; non-finite components count as zero.
fn normalized(v: &[f32]) -> Vec<f32> {
    let mut out: Vec<f32> = v
        .iter()
        .map(|&x| if x.is_finite() { x } else { 0.0 })
        .collect();
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in &mut out {
            *x /= norm;
        }
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn centroid(normed: &[Vec<f32>], members: &[usize]) -> Vec<f32> {
    let dim = normed.first().map_or(0, Vec::len);
    let mut sum = vec![0.0f32; dim];
    for &i in members {
        for (s, x) in sum.iter_mut().zip(&normed[i]) {
            *s += x;
        }
    }
    normalized(&sum)
}

/// Centroids of the current labels; `None` when a cluster has emptied.
fn centroids_of(normed: &[Vec<f32>], labels: &[usize], k: usize) -> Option<Vec<Vec<f32>>> {
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (i, &label) in labels.iter().enumerate() {
        members[label].push(i);
    }
    if members.iter().any(Vec::is_empty) {
        return None;
    }
    Some(members.iter().map(|m| centroid(normed, m)).collect())
}

/// Average-linkage agglomerative clustering on cosine similarity, by the
/// nearest-neighbour chain: `O(m²)` time and an `m²/2` matrix. Returns the
/// `m - 1` merges `(a, b, similarity)` in chain order; average linkage is
/// reducible, so sorting them by similarity gives the dendrogram.
fn average_linkage(items: &[&[f32]]) -> Vec<(usize, usize, f32)> {
    let m = items.len();
    let mut sim = Condensed::new(m);
    for i in 0..m {
        for j in (i + 1)..m {
            sim.set(i, j, dot(items[i], items[j]));
        }
    }
    let mut size = vec![1usize; m];
    let mut active = vec![true; m];
    let mut chain: Vec<usize> = Vec::with_capacity(m);
    let mut merges = Vec::with_capacity(m.saturating_sub(1));
    let mut remaining = m;
    let mut cursor = 0;

    while remaining > 1 {
        if chain.is_empty() {
            while !active[cursor] {
                cursor += 1;
            }
            chain.push(cursor);
        }
        loop {
            let a = chain[chain.len() - 1];
            let prev = chain.len().checked_sub(2).map(|i| chain[i]);
            let mut best = a;
            let mut best_sim = f32::NEG_INFINITY;
            for (c, &is_active) in active.iter().enumerate() {
                if c == a || !is_active {
                    continue;
                }
                let s = sim.get(a, c);
                // Ties go to the previous chain element, which is what
                // guarantees the chain ends in a reciprocal pair.
                if s > best_sim || (s == best_sim && Some(c) == prev) {
                    best_sim = s;
                    best = c;
                }
            }
            if Some(best) == prev {
                break;
            }
            chain.push(best);
        }

        let a = chain.pop().expect("chain holds the reciprocal pair");
        let b = chain.pop().expect("chain holds the reciprocal pair");
        let (keep, gone) = (a.min(b), a.max(b));
        merges.push((keep, gone, sim.get(keep, gone)));
        let (wk, wg) = (size[keep] as f32, size[gone] as f32);
        for (c, &is_active) in active.iter().enumerate() {
            if c == keep || c == gone || !is_active {
                continue;
            }
            let merged = (wk * sim.get(keep, c) + wg * sim.get(gone, c)) / (wk + wg);
            sim.set(keep, c, merged);
        }
        size[keep] += size[gone];
        active[gone] = false;
        remaining -= 1;
    }
    merges
}

/// Cut the dendrogram at the last merge that still leaves `k` large clusters
/// and return those clusters (positions into the clustered items); small ones
/// are left out for the caller to assign. When no cut has `k` large clusters
/// (one party barely spoke), cut to exactly `k` clusters of any size.
fn cut_to_k(m: usize, merges: &[(usize, usize, f32)], k: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..merges.len()).collect();
    order.sort_by(|&a, &b| {
        merges[b]
            .2
            .partial_cmp(&merges[a].2)
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    let min_size = ((m as f64 * MIN_CLUSTER_FRACTION).ceil() as usize).max(2);

    let mut sets = DisjointSets::new(m);
    let mut large = 0usize;
    let mut last_with_k: Option<usize> = None;
    for (step, &mi) in order.iter().enumerate() {
        let (a, b, _) = merges[mi];
        let (ra, rb) = (sets.find(a), sets.find(b));
        if ra == rb {
            continue;
        }
        let before =
            usize::from(sets.size[ra] >= min_size) + usize::from(sets.size[rb] >= min_size);
        let root = sets.union(ra, rb);
        large = large + usize::from(sets.size[root] >= min_size) - before;
        if large >= k {
            last_with_k = Some(step + 1);
        }
    }

    let (steps, only_large) = match last_with_k {
        Some(steps) => (steps, true),
        None => (m - k, false),
    };
    let mut sets = DisjointSets::new(m);
    for &mi in &order[..steps] {
        let (a, b, _) = merges[mi];
        let (ra, rb) = (sets.find(a), sets.find(b));
        if ra != rb {
            sets.union(ra, rb);
        }
    }
    let mut by_root: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        let root = sets.find(i);
        by_root[root].push(i);
    }
    by_root
        .into_iter()
        .filter(|g| !g.is_empty() && (!only_large || g.len() >= min_size))
        .collect()
}

/// Upper triangle of a symmetric matrix, diagonal excluded.
struct Condensed {
    m: usize,
    data: Vec<f32>,
}

impl Condensed {
    fn new(m: usize) -> Self {
        Self {
            m,
            data: vec![0.0; m * m.saturating_sub(1) / 2],
        }
    }

    fn index(&self, i: usize, j: usize) -> usize {
        let (i, j) = if i < j { (i, j) } else { (j, i) };
        i * (2 * self.m - i - 1) / 2 + (j - i - 1)
    }

    fn get(&self, i: usize, j: usize) -> f32 {
        self.data[self.index(i, j)]
    }

    fn set(&mut self, i: usize, j: usize, value: f32) {
        let idx = self.index(i, j);
        self.data[idx] = value;
    }
}

struct DisjointSets {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl DisjointSets {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[x] != root {
            let next = self.parent[x];
            self.parent[x] = root;
            x = next;
        }
        root
    }

    /// Union of two roots; returns the new root.
    fn union(&mut self, a: usize, b: usize) -> usize {
        let (big, small) = if self.size[a] >= self.size[b] {
            (a, b)
        } else {
            (b, a)
        };
        self.parent[small] = big;
        self.size[big] += self.size[small];
        big
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random numbers in [-1, 1).
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn basis(dim: usize, axis: usize) -> Vec<f32> {
        let mut v = vec![0.0; dim];
        v[axis] = 1.0;
        v
    }

    fn around(center: &[f32], spread: f32, rng: &mut Lcg) -> Vec<f32> {
        center.iter().map(|&c| c + spread * rng.next()).collect()
    }

    /// Labels agree with the truth up to a renaming, and each true group maps
    /// to its own label.
    fn assert_partition(labels: &[usize], truth: &[usize]) {
        let mut map: HashMap<usize, usize> = HashMap::new();
        for (&l, &t) in labels.iter().zip(truth) {
            let mapped = *map.entry(t).or_insert(l);
            assert_eq!(mapped, l, "true group {t} split across labels");
        }
        let distinct: std::collections::HashSet<_> = map.values().collect();
        assert_eq!(distinct.len(), map.len(), "two true groups share a label");
    }

    #[test]
    fn test_parse_num_speakers() {
        assert_eq!(parse_num_speakers(None), 2);
        assert_eq!(parse_num_speakers(Some("")), 2);
        assert_eq!(parse_num_speakers(Some("two")), 2);
        assert_eq!(parse_num_speakers(Some("-1")), 2);
        assert_eq!(parse_num_speakers(Some("0")), 0);
        assert_eq!(parse_num_speakers(Some(" 3 ")), 3);
        assert_eq!(parse_num_speakers(Some("99")), MAX_NUM_SPEAKERS);
    }

    #[test]
    fn test_cluster_fixed_two_speakers_and_a_greeting() {
        // Operator 60 windows, client 30, a recorded greeting 3 in a third
        // direction: still exactly two speakers, the greeting joins one of them.
        let mut rng = Lcg(1);
        let (op, client, ivr) = (basis(8, 0), basis(8, 1), basis(8, 2));
        let mut embeddings = Vec::new();
        let mut truth = Vec::new();
        for _ in 0..3 {
            embeddings.push(around(&ivr, 0.2, &mut rng));
            truth.push(9);
        }
        for i in 0..90 {
            let (center, t) = if i % 3 == 2 { (&client, 1) } else { (&op, 0) };
            embeddings.push(around(center, 0.3, &mut rng));
            truth.push(t);
        }
        let c = cluster_fixed(&embeddings, 2);
        assert_eq!(c.centroids.len(), 2);
        let distinct: std::collections::HashSet<_> = c.labels.iter().collect();
        assert_eq!(distinct.len(), 2);
        assert_partition(&c.labels[3..], &truth[3..]);
    }

    #[test]
    fn test_cluster_fixed_keeps_one_voice_together_when_it_varies() {
        // The operator's voice comes in two shades (headset moved), each closer
        // to the other than to the client: the shades must not become the two
        // speakers while the client is folded into one of them.
        let mut rng = Lcg(2);
        let shade_a = vec![1.0, 0.35, 0.0, 0.0];
        let shade_b = vec![1.0, -0.35, 0.0, 0.0];
        let client = vec![0.0, 0.0, 1.0, 0.0];
        let mut embeddings = Vec::new();
        let mut truth = Vec::new();
        for i in 0..120 {
            let (center, t) = match i % 4 {
                0 => (&shade_a, 0),
                1 => (&shade_b, 0),
                2 => (&shade_a, 0),
                _ => (&client, 1),
            };
            embeddings.push(around(center, 0.1, &mut rng));
            truth.push(t);
        }
        let c = cluster_fixed(&embeddings, 2);
        assert_partition(&c.labels, &truth);
    }

    #[test]
    fn test_cluster_fixed_client_says_little() {
        // The client speaks 3 windows of 100 — below the large-cluster size —
        // and still comes back as the second speaker.
        let mut rng = Lcg(3);
        let (op, client) = (basis(6, 0), basis(6, 1));
        let mut embeddings = Vec::new();
        let mut truth = Vec::new();
        for i in 0..100 {
            let (center, t) = if i == 40 || i == 41 || i == 77 {
                (&client, 1)
            } else {
                (&op, 0)
            };
            embeddings.push(around(center, 0.15, &mut rng));
            truth.push(t);
        }
        let c = cluster_fixed(&embeddings, 2);
        assert_partition(&c.labels, &truth);
    }

    #[test]
    fn test_cluster_fixed_degenerate_inputs() {
        let empty: Vec<Vec<f32>> = Vec::new();
        assert!(cluster_fixed(&empty, 2).labels.is_empty());
        let one = vec![vec![1.0, 0.0]];
        assert_eq!(cluster_fixed(&one, 2).labels, vec![0]);
        let same = vec![vec![1.0, 0.0]; 10];
        assert_eq!(cluster_fixed(&same, 1).labels, vec![0; 10]);
        // Non-finite components do not poison the similarity matrix.
        let mut noisy = vec![vec![1.0, 0.0]; 5];
        noisy.extend(vec![vec![0.0, 1.0]; 5]);
        noisy[2] = vec![f32::NAN, 1.0];
        assert_eq!(cluster_fixed(&noisy, 2).labels.len(), 10);
    }

    #[test]
    fn test_cluster_fixed_subsamples_long_calls() {
        // More windows than the matrix limit: clustered on a subsample, then
        // every window is assigned.
        let mut rng = Lcg(4);
        let (a, b) = (basis(16, 3), basis(16, 7));
        let n = MAX_CLUSTERED + 1200;
        let mut embeddings = Vec::with_capacity(n);
        let mut truth = Vec::with_capacity(n);
        for i in 0..n {
            let (center, t) = if (i / 7) % 2 == 0 { (&a, 0) } else { (&b, 1) };
            embeddings.push(around(center, 0.2, &mut rng));
            truth.push(t);
        }
        let c = cluster_fixed(&embeddings, 2);
        assert_eq!(c.labels.len(), n);
        assert_partition(&c.labels, &truth);
    }

    #[test]
    fn test_analysis_windows() {
        let w = analysis_windows(&[
            Span::new(0.0, 4.0),
            Span::new(5.0, 5.8),
            Span::new(7.0, 7.2),
        ]);
        let spans: Vec<(f64, f64, bool)> = w
            .iter()
            .map(|w| (w.span.start, w.span.end, w.reliable))
            .collect();
        assert_eq!(
            spans,
            vec![(0.0, 3.0, true), (1.0, 4.0, true), (5.0, 5.8, false)]
        );
    }

    #[test]
    fn test_center_embeddings_removes_the_shared_line() {
        // Two voices sharing a strong common component (the phone line): raw
        // cosine 0.96, after centring they point apart, each voice stays
        // consistent with itself.
        let a = vec![5.0, 1.0, 0.0];
        let b = vec![5.0, 0.0, 1.0];
        let embeddings = vec![a.clone(), b.clone(), a, b];
        let windows = vec![
            Window {
                span: Span::new(0.0, 3.0),
                reliable: true,
            };
            4
        ];
        assert!(dot(&normalized(&embeddings[0]), &normalized(&embeddings[1])) > 0.95);
        let c = center_embeddings(&embeddings, &windows);
        assert!(
            dot(&c[0], &c[1]) < -0.9,
            "centred voices should be opposite"
        );
        assert!(dot(&c[0], &c[2]) > 0.99);
    }

    #[test]
    fn test_smooth_labels_turns_change_at_pauses() {
        // Speaker A ≈ [1, 0], B ≈ [0, 1]. A continuous stretch of A holds one
        // window that only leans to B; after a pause B speaks. The lean is
        // smoothed away, the change at the pause stays.
        let embeddings = vec![
            vec![1.0, 0.0],
            vec![1.0, 0.1],
            vec![0.6, 0.8],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![0.1, 1.0],
        ];
        let spans = vec![
            Span::new(0.0, 3.0),
            Span::new(1.5, 4.5),
            Span::new(3.0, 6.0),
            Span::new(4.5, 7.5),
            Span::new(8.0, 11.0),
            Span::new(9.5, 12.5),
        ];
        let labels = vec![0, 0, 1, 0, 1, 1];
        assert_eq!(
            smooth_labels(&embeddings, &spans, &labels, 2, 0.5),
            vec![0, 0, 0, 0, 1, 1]
        );
        // Without the penalty every window keeps its nearest speaker.
        assert_eq!(smooth_labels(&embeddings, &spans, &labels, 2, 0.0), labels);
    }

    /// 16 kHz test signal: `parts` of (seconds, frequency Hz, amplitude);
    /// frequency 0 is near-silent line noise.
    fn signal(parts: &[(f64, f64, f32)]) -> Vec<f32> {
        let mut rng = Lcg(5);
        let mut out = Vec::new();
        for &(secs, freq, amp) in parts {
            let n = (secs * 16_000.0) as usize;
            for i in 0..n {
                let t = i as f64 / 16_000.0;
                let v = if freq > 0.0 {
                    amp * (2.0 * std::f64::consts::PI * freq * t).sin() as f32
                } else {
                    0.0
                };
                out.push(v + 0.0005 * rng.next());
            }
        }
        out
    }

    /// Embedding from the zero-crossing rate: low and high voices point in
    /// different directions, with a smooth mix in between.
    fn zcr_embedding(chunk: &[f32]) -> Vec<f32> {
        let crossings = chunk
            .windows(2)
            .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
            .count() as f32;
        let f = (crossings / chunk.len().max(1) as f32 / 0.15).min(1.0);
        vec![1.0 - f, f]
    }

    #[test]
    fn test_speech_regions_follow_the_noise_floor() {
        // A loud and a quiet party (20 dB apart) separated by pauses: both are
        // speech, the pauses are not.
        let samples = signal(&[
            (1.0, 0.0, 0.0),
            (2.0, 220.0, 0.3),
            (0.6, 0.0, 0.0),
            (1.5, 1000.0, 0.03),
            (1.0, 0.0, 0.0),
        ]);
        let regions = speech_regions(&samples, 16_000, &[]);
        assert_eq!(regions.len(), 2, "{regions:?}");
        assert!((regions[0].start - 1.0).abs() < 0.05 && (regions[0].end - 3.0).abs() < 0.05);
        assert!((regions[1].start - 3.6).abs() < 0.05 && (regions[1].end - 5.1).abs() < 0.05);
    }

    #[test]
    fn test_diarize_two_parties_every_word_labelled() {
        // Greeting (500 Hz), then the operator (220 Hz) and the client
        // (1000 Hz, quieter) take turns. Exactly two speakers, the operator —
        // first human voice — after the greeting folds in, and every word of a
        // turn carries its party's label.
        let turns: &[(f64, f64, f32)] = &[
            (1.5, 500.0, 0.2),
            (0.4, 0.0, 0.0),
            (3.0, 220.0, 0.3),
            (0.5, 0.0, 0.0),
            (2.0, 1000.0, 0.05),
            (0.4, 0.0, 0.0),
            (4.0, 220.0, 0.3),
            (0.6, 0.0, 0.0),
            (3.0, 1000.0, 0.05),
            (0.5, 0.0, 0.0),
            (2.5, 220.0, 0.3),
        ];
        let samples = signal(turns);
        let mut words = Vec::new();
        let mut truth = Vec::new();
        let mut t = 0.0;
        for &(secs, freq, _) in turns {
            if freq == 220.0 || freq == 1000.0 {
                let mut w = t + 0.3;
                while w + 0.4 < t + secs {
                    words.push(Span::new(w, w + 0.3));
                    truth.push(if freq == 220.0 { 0 } else { 1 });
                    w += 0.5;
                }
            }
            t += secs;
        }
        let mut calls = 0;
        let outcome = diarize(&samples, 16_000, &words, 2, |chunk| {
            calls += 1;
            Ok(Some(zcr_embedding(chunk)))
        })
        .unwrap()
        .expect("speech present");
        assert!(calls > 0);
        assert_eq!(outcome.labels.len(), words.len());
        assert_eq!(outcome.num_speakers, 2);
        let labels: Vec<usize> = outcome.labels.iter().map(|&l| l as usize).collect();
        assert_partition(&labels, &truth);
        assert_eq!(outcome.labels[0], 0, "first to speak is speaker 0");
    }

    #[test]
    fn test_diarize_stops_on_budget() {
        let samples = signal(&[(3.0, 220.0, 0.3)]);
        let words = [Span::new(0.5, 0.8)];
        let result = diarize(&samples, 16_000, &words, 2, |_| Err(Stop));
        assert_eq!(result, Err(Stop));
    }

    #[test]
    fn test_diarize_nothing_to_label() {
        let samples = signal(&[(2.0, 0.0, 0.0)]);
        assert_eq!(
            diarize(&samples, 16_000, &[], 2, |c| Ok(Some(zcr_embedding(c)))),
            Ok(None)
        );
        // Every window rejected by the embedder.
        let words = [Span::new(0.5, 0.9)];
        assert_eq!(diarize(&samples, 16_000, &words, 2, |_| Ok(None)), Ok(None));
    }

    #[test]
    fn test_label_words_reaches_words_outside_windows() {
        let windows = [Span::new(1.0, 2.5), Span::new(4.0, 5.5)];
        let labels = [7u32, 9u32];
        let words = [
            Span::new(0.0, 0.2),
            Span::new(1.6, 1.8),
            Span::new(3.5, 3.6),
            Span::new(9.0, 9.5),
        ];
        assert_eq!(label_words(&words, &windows, &labels), vec![7, 7, 9, 9]);
    }

    #[test]
    fn test_renumber_by_appearance() {
        assert_eq!(
            renumber_by_appearance(&[5, 5, 2, 5, 9, 2]),
            vec![0, 0, 1, 0, 2, 1]
        );
    }

    #[test]
    fn test_nearest_turn_labels_fill_gaps() {
        let turns = [(Span::new(0.0, 2.0), 3), (Span::new(5.0, 6.0), 1)];
        let words = [
            Span::new(1.0, 1.2),
            Span::new(2.4, 2.6),
            Span::new(4.4, 4.6),
            Span::new(8.0, 8.2),
        ];
        assert_eq!(
            nearest_turn_labels(&words, &turns),
            vec![Some(3), Some(3), Some(1), Some(1)]
        );
        assert_eq!(nearest_turn_labels(&words, &[]), vec![None; 4]);
    }
}
