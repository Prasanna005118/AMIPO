#!/usr/bin/env python3
"""Final fixed CTSP application for LINKSOCIAL bios.

Applies the frozen V3 EN->DE->EN transformation and acceptance policy to every
eligible non-empty bio in the requested dataset splits. No model or threshold
is fitted on validation/test data. The script writes a separate protected
parquet plus complete candidate and manual-review audits; it never overwrites
source data or baseline results.
"""
from __future__ import annotations
import argparse, gc, json, logging, random, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/cross_platform/linksocial/profiles.parquet'
OUT = ROOT / 'results/protectors/research/stylometric_backtranslation_final'
CACHE = Path.home() / '.cache/huggingface/hub'
EN_DE = CACHE / 'models--Helsinki-NLP--opus-mt-en-de/snapshots/6183067f769a302e3861815543b9f312c71b0ca4'
DE_EN = CACHE / 'models--Helsinki-NLP--opus-mt-de-en/snapshots/1a922f3b32a8e809e17a47d4b32142d8105924e5'
SEMANTIC_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'

EN_MARKERS = set('the and is are was were with for from of to in on at my your our you we i he she they it this that have has had love work working based professional consultant designer developer father mother coach writer founder photographer business marketing technology engineer artist creative a an as by who which its their his her me am do does not just about into over live living make making looking seeking'.split())
FOREIGN_MARKERS = set('je suis mon ma mes chez avec pour dans une des les est et le la du de que y en ella ellas ellos ellos los las una uno con para soy trabajo mi mis el es del por que un una y los der die das und ist mit ein eine ich bin mein meine auf von für en et avec les des une mon ma suis dans du le la il elle est nos vous nous au aux das ist und ich meine mijn het een van voor bij met de het en ik hij zij niet para como los las del una uno soy mi en de el la y con los las os as uma dos das und ist mit'.split())
STOP = set('a an the and or but if then else of to in on at for from by with as is am are was were be been being have has had do does did this that these those it its i me my we our you your he she they them their who which what when where how not no just into over under'.split())

# Mask exact strings that should not be paraphrased. Capitalized tokens are
# deliberately protected even at sentence starts; this is conservative by design.
PROTECT_PATTERNS = [
    re.compile(r'"[^"\n]{1,300}"|“[^”\n]{1,300}”'),
    re.compile(r'https?://[^\s<>()]+|www\.[^\s<>()]+', re.I),
    re.compile(r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', re.I),
    re.compile(r'(?<!\w)@[A-Za-z0-9_.]{2,}'),
    re.compile(r'(?<!\w)#[A-Za-z0-9_]+'),
    re.compile(r'\b(?:\+?\d[\d().\-/ ]{5,}\d)\b'),
    re.compile(r'\b(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?\b'),
    re.compile(r'\b(?:Ph\.?D\.?|M\.?B\.?A\.?|B\.?S\.?|B\.?A\.?|M\.?S\.?|M\.?A\.?|B\.?Tech|M\.?Tech|CEO|CTO|CFO|COO|CIO|CPA|MD|RN|JD|LLM)\b', re.I),
    re.compile(r'\b[A-Z]{2,}(?:[-&][A-Z]{2,})*\b'),
    re.compile(r"\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*(?:\s+(?:[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*|of|the|and|&)){1,6}\b"),
    re.compile(r"\b[A-Z][a-z]{2,}(?:[-'][A-Za-z]+)*\b"),
]
# Protect polarity, modality, qualifications and professional-role phrases.
ANCHOR_PATTERNS = [
    re.compile(r'\b(?:not|no|never|without|neither|nor|only|always|formerly|previously|currently|currently|ex[- ]?)\b', re.I),
    re.compile(r'\b(?:Ph\.?D\.?\s+(?:candidate|student|holder)|doctoral\s+(?:candidate|student)|master[’\']?s\s+degree|bachelor[’\']?s\s+degree|degree\s+in\s+[A-Za-z ]{2,35})\b', re.I),
    re.compile(r'\b(?:chief\s+\w+\s+officer|(?:senior\s+|junior\s+|head\s+of\s+)?(?:director|manager|engineer|professor|researcher|founder|co-founder|president|vice president|owner|artist|designer|consultant|teacher|doctor|lawyer|journalist|filmmaker|photographer|producer|developer|student|candidate))\b', re.I),
]
PLACEHOLDER = re.compile(r'ZXQKEEP\d{4}QXZ')


def detect_english(text: str) -> tuple[bool, str]:
    words = re.findall(r"[a-zA-ZÀ-ÿ']+", text.lower())
    if len(words) < 8:
        return False, 'short_bio'
    foreign = sum(w in FOREIGN_MARKERS for w in words)
    english = sum(w in EN_MARKERS for w in words)
    # Reject mixed/non-English material rather than trying to translate it.
    if foreign >= 1:
        return False, 'foreign_or_mixed_language_marker'
    if english < 3 or english / max(1, len(words)) < 0.07:
        return False, 'low_english_confidence'
    return True, 'english_heuristic'


def mask_spans(text: str):
    spans = []
    for pattern in PROTECT_PATTERNS + ANCHOR_PATTERNS:
        spans.extend((m.start(), m.end()) for m in pattern.finditer(text))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    pieces, mapping, pos = [], {}, 0
    for i, (a, b) in enumerate(merged):
        key = f'ZXQKEEP{i:04d}QXZ'
        pieces.extend([text[pos:a], key])
        mapping[key] = text[a:b]
        pos = b
    pieces.append(text[pos:])
    return ''.join(pieces), mapping


def restore(text: str, mapping: dict[str, str]):
    intact = all(text.count(k) == 1 for k in mapping)
    for k, v in mapping.items():
        text = text.replace(k, v)
    return text, intact


def content_words(text: str):
    return [w for w in re.findall(r"[a-zA-Z0-9']+", text.lower()) if len(w) > 2 and w not in STOP]


def content_scores(before: str, after: str):
    a, b = content_words(before), content_words(after)
    aset, bset = set(a), set(b)
    recall = len(aset & bset) / max(1, len(aset))
    precision = len(aset & bset) / max(1, len(bset))
    return recall, precision


def repetition(text: str):
    words = re.findall(r'\b\w+\b', text.lower())
    pairs = list(zip(words, words[1:]))
    return 1 - len(set(pairs)) / max(1, len(pairs)) if len(pairs) >= 4 else 0.0


def load_translation(path: Path):
    if not path.exists():
        raise FileNotFoundError(f'Cached translation model missing: {path}')
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(path), local_files_only=True).eval()
    return tok, model


def translate(texts, tok, model, batch, maxlen):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i+batch], return_tensors='pt', padding=True, truncation=True, max_length=maxlen)
        with torch.inference_mode():
            gen = model.generate(**enc, num_beams=2, do_sample=False, max_length=maxlen, early_stopping=True)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        logging.info('Translated %d/%d', len(out), len(texts))
    return out


def embed(texts, tok, model, batch=16):
    chunks = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i+batch], return_tensors='pt', padding=True, truncation=True, max_length=256)
        with torch.inference_mode():
            h = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            chunks.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
    return np.vstack(chunks) if chunks else np.empty((0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', type=str, default='train,validation,test',
                    help='Comma-separated split names to transform; default: train,validation,test')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--semantic-threshold', type=float, default=0.95)
    ap.add_argument('--content-recall-threshold', type=float, default=0.85)
    ap.add_argument('--content-precision-threshold', type=float, default=0.80)
    ap.add_argument('--min-length-ratio', type=float, default=0.85)
    ap.add_argument('--max-length-ratio', type=float, default=1.15)
    ap.add_argument('--max-length', type=int, default=256)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    original = pd.read_parquet(INPUT)
    required = {'identity_id', 'platform', 'bio', 'split'}
    if not required.issubset(original.columns):
        raise ValueError(f'Missing required columns: {required - set(original.columns)}')

    df = original.copy().reset_index(drop=True)
    df['bio'] = df['bio'].fillna('').astype(str)
    requested_splits = [x.strip() for x in a.splits.split(',') if x.strip()]
    if not requested_splits:
        raise ValueError('No split names supplied. Example: --splits train,validation,test')
    unknown_splits = sorted(set(requested_splits) - set(df['split'].astype(str).unique()))
    if unknown_splits:
        raise ValueError(f'Requested split(s) not present in data: {unknown_splits}')

    selected = df['split'].astype(str).isin(requested_splits) & df['bio'].str.strip().ne('')
    candidates_all = df.loc[selected].copy()
    candidates_all['source_index'] = candidates_all.index.astype(int)
    language_results = candidates_all['bio'].map(detect_english)
    eligible_mask = language_results.map(lambda x: x[0])
    candidates = candidates_all.loc[eligible_mask].copy()
    candidates['language_reason'] = language_results.loc[eligible_mask].map(lambda x: x[1])
    skipped = candidates_all.loc[~eligible_mask].copy()
    skipped['language_reason'] = language_results.loc[~eligible_mask].map(lambda x: x[1])

    split_counts = {
        str(split): {
            'selected_nonempty_profiles': int((selected & df['split'].astype(str).eq(str(split))).sum()),
            'english_candidates': int((candidates['split'].astype(str) == str(split)).sum()),
            'skipped_nonempty_profiles': int((skipped['split'].astype(str) == str(split)).sum()),
        }
        for split in requested_splits
    }
    logging.info('Rows=%d; selected non-empty=%d; English candidates=%d; skipped=%d; splits=%s',
                 len(df), len(candidates_all), len(candidates), len(skipped), split_counts)

    masked, maps = [], []
    for text in candidates['bio'].tolist():
        m, mp = mask_spans(text)
        masked.append(m)
        maps.append(mp)

    tok, model = load_translation(EN_DE)
    german = translate(masked, tok, model, a.batch_size, a.max_length)
    del tok, model
    gc.collect()
    tok, model = load_translation(DE_EN)
    back = translate(german, tok, model, a.batch_size, a.max_length)
    del tok, model
    gc.collect()

    restored, intact = [], []
    for text, mapping in zip(back, maps):
        candidate, ok = restore(text, mapping)
        restored.append(candidate)
        intact.append(ok)

    # Model is already cached from v2; do not attempt a network download.
    logging.info('Loading cached semantic model: %s', SEMANTIC_MODEL)
    st = AutoTokenizer.from_pretrained(SEMANTIC_MODEL, local_files_only=True)
    sm = AutoModel.from_pretrained(SEMANTIC_MODEL, local_files_only=True).eval()
    vectors = embed(candidates['bio'].tolist() + restored, st, sm)
    del st, sm
    gc.collect()
    n = len(candidates)
    similarities = (vectors[:n] * vectors[n:]).sum(1) if n else np.array([])

    audit, replacements = [], {}
    for i, row in enumerate(candidates.itertuples(index=False)):
        before, after = row.bio, restored[i]
        recall, precision = content_scores(before, after)
        length_ratio = len(after.strip()) / max(1, len(before.strip()))
        rep = repetition(after)
        # Critical words/phrases are masked; this additionally checks polarity tokens.
        checks = {
            'changed': before.strip() != after.strip(),
            'protected_spans_intact': bool(intact[i]),
            'semantic_similarity_ok': float(similarities[i]) >= a.semantic_threshold,
            'content_recall_ok': recall >= a.content_recall_threshold,
            'content_precision_ok': precision >= a.content_precision_threshold,
            'length_ratio_ok': a.min_length_ratio <= length_ratio <= a.max_length_ratio,
            'repetition_ok': rep <= 0.10,
        }
        accepted = all(checks.values())
        if accepted:
            replacements[int(row.source_index)] = after
        audit.append({
            'source_index': int(row.source_index), 'identity_id': row.identity_id, 'platform': row.platform, 'split': row.split, 'language_reason': row.language_reason,
            'original_bio': before, 'backtranslated_bio': after,
            'semantic_similarity': float(similarities[i]), 'content_recall': recall,
            'content_precision': precision, 'length_ratio': length_ratio,
            'repetition_ratio': rep, 'protected_span_count': len(maps[i]),
            **checks, 'accepted': accepted,
            'rejection_reasons': ';'.join(k for k, v in checks.items() if not v),
            'manual_review_required': accepted,
        })

    protected = df.copy()
    for idx, value in replacements.items():
        protected.at[idx, 'bio'] = value

    nonbio = [c for c in original.columns if c != 'bio']
    nonbio_ok = original.reset_index(drop=True)[nonbio].equals(protected[nonbio])
    row_count_ok = len(original) == len(protected)
    split_values_ok = original.reset_index(drop=True)['split'].equals(protected['split'])
    empty = original.reset_index(drop=True)['bio'].fillna('').astype(str).str.strip().eq('')
    empty_ok = original.reset_index(drop=True).loc[empty, 'bio'].fillna('').astype(str).equals(
        protected.loc[empty, 'bio'].fillna('').astype(str))
    untouched_splits = ~protected['split'].astype(str).isin(requested_splits)
    untouched_ok = original.reset_index(drop=True).loc[untouched_splits, 'bio'].fillna('').astype(str).equals(
        protected.loc[untouched_splits, 'bio'].fillna('').astype(str))
    if not (nonbio_ok and row_count_ok and split_values_ok and empty_ok and untouched_ok):
        raise RuntimeError('Integrity check failed; outputs not written.')

    OUT.mkdir(parents=True, exist_ok=True)
    data_path = OUT / 'linksocial_profiles_ctsp_protected.parquet'
    audit_path = OUT / 'ctsp_candidate_audit.csv'
    review_path = OUT / 'ctsp_manual_review.csv'
    manifest_path = OUT / 'run_manifest.json'
    protected.to_parquet(data_path, index=False)
    audit_df = pd.DataFrame(audit)
    audit_df.to_csv(audit_path, index=False)
    audit_df[audit_df['accepted']].to_csv(review_path, index=False)
    skipped_path = OUT / 'ctsp_skipped_profiles.csv'
    skipped[['source_index', 'identity_id', 'platform', 'split', 'language_reason', 'bio']].to_csv(skipped_path, index=False)

    manifest = {
        'protector_name': 'Conservative Translation-Based Stylometric Perturbation (CTSP)',
        'method': 'Fixed conservative EN-DE-EN back-translation with phrase/entity/anchor masking and multilingual embedding acceptance gate',
        'semantic_model': SEMANTIC_MODEL,
        'input': str(INPUT),
        'output': str(data_path),
        'candidate_audit': str(audit_path),
        'manual_review': str(review_path),
        'skipped_profiles_audit': str(skipped_path),
        'requested_splits': requested_splits,
        'split_counts': split_counts,
        'thresholds': {'semantic_cosine': a.semantic_threshold, 'content_recall': a.content_recall_threshold,
                       'content_precision': a.content_precision_threshold, 'length_ratio': [a.min_length_ratio, a.max_length_ratio],
                       'repetition_ratio_max': 0.10},
        'decoding': {'num_beams': 2, 'do_sample': False, 'max_length': a.max_length},
        'seed': a.seed,
        'selected_nonempty_profiles': int(len(candidates_all)),
        'english_candidates': int(len(candidates)),
        'skipped_nonempty_profiles': int(len(skipped)),
        'accepted_transformations': int(len(replacements)),
        'rejected_candidates': int(len(candidates)-len(replacements)),
        'accepted_by_split': {str(k): int(v) for k, v in audit_df[audit_df['accepted']].groupby('split').size().to_dict().items()},
        'mean_semantic_similarity_all_candidates': float(np.mean(similarities)) if len(similarities) else None,
        'integrity': {'non_bio_columns_unchanged': bool(nonbio_ok), 'row_count_unchanged': bool(row_count_ok),
                      'split_assignments_unchanged': bool(split_values_ok), 'empty_bios_unchanged': bool(empty_ok),
                      'unrequested_splits_unchanged': bool(untouched_ok)},
        'evaluation_protocol': {
            'frozen_attacker': 'Train on original train split; evaluate on CTSP-protected test split.',
            'adaptive_attacker': 'Train on CTSP-protected train split; select threshold on CTSP-protected validation split; evaluate on CTSP-protected test split.',
            'note': 'This script only generates protected data and audits; it does not train or evaluate attackers.'
        },
        'limitations': [
            'Language detection and protected-span detection are conservative heuristics, not complete language identification or NER.',
            'Embedding cosine is a semantic proxy, not proof of factual equivalence; accepted candidates are flagged for manual review.',
            'The same frozen transformation and acceptance thresholds are applied to each requested split; no validation/test outcomes are used for fitting or tuning.',
            'This is an empirical perturbation method and provides no formal differential-privacy guarantee.',
            'The method may leave many bios unchanged due to language, length, masking, or acceptance filters.'
        ]
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')

    print('\\n' + '='*64)
    print('CONSERVATIVE TRANSLATION-BASED STYLOMETRIC PERTURBATION COMPLETE')
    print('='*64)
    print(f'Splits: {requested_splits}')
    print(f'Selected non-empty profiles: {len(candidates_all)}')
    print(f'English candidates: {len(candidates)} | skipped: {len(skipped)}')
    print(f'Accepted: {len(replacements)} | rejected: {len(candidates)-len(replacements)}')
    if len(similarities):
        print(f'Mean semantic cosine: {np.mean(similarities):.4f}')
    print(f'Integrity: non-bio={nonbio_ok}, rows={row_count_ok}, splits={split_values_ok}, empty={empty_ok}, unrequested={untouched_ok}')
    print(f'Data: {data_path}\\nAudit: {audit_path}\\nManual review: {review_path}\\nManifest: {manifest_path}')

if __name__ == '__main__':
    main()
