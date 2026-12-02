"""Score coding isoforms independently and keep the annotation hierarchy intact."""
import csv
import gzip
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from oriongeno.gene_filter import annotation, scoring
from oriongeno.gene_filter.refilter import filtered_path


def row(kind, lo, hi, attrs):
    return ['chr', 'OrionGeno', kind, str(lo), str(hi), '.', '+', '0' if kind == 'CDS' else '.', attrs]


@pytest.mark.parametrize('mode,cutoff,expected', [
    ('none', None, {'a', 'b'}), ('none', 0.75, {'a', 'b'}),
    ('learned', None, {'b'}), ('learned', 0.5, {'b'}), ('learned', 0.75, set()),
])
@pytest.mark.parametrize('suffix', ['gff3', 'gtf.gz'])
def test_scores_and_inclusive_cutoff(tmp_path, monkeypatch, mode, cutoff, expected, suffix):
    rows = [row('gene', 1, 90, 'ID=g;gene_biotype=protein_coding'),
            row('mRNA', 1, 12, 'ID=a;Parent=g'), row('CDS', 1, 12, 'Parent=a'),
            row('mRNA', 30, 53, 'ID=b;Parent=g'), row('CDS', 30, 53, 'Parent=b'),
            row('gene', 80, 90, 'ID=n'), row('transcript', 80, 90, 'ID=c;Parent=n'),
            row('exon', 80, 90, 'Parent=c')]
    def matrix(examples, _prior):
        metadata, chains, _, _, total = examples
        assert [m['id'] for m in metadata] == ['a', 'b']
        assert [m['cds_bases'] for m in metadata] == [12, 24]
        return np.array([[.25], [.5]]), metadata, ['p'], total
    monkeypatch.setattr(scoring, '_feature_matrix', matrix)
    monkeypatch.setitem(sys.modules, 'xgboost', SimpleNamespace(
        Booster=lambda: SimpleNamespace(load_model=lambda path: None, predict=lambda data: data[:, 0]),
        DMatrix=lambda data: data))
    out = tmp_path/('out.'+suffix)
    scoring.score_prediction_rows(rows, {'chr': SimpleNamespace(seq='A'*100)},
                                  SimpleNamespace(read=lambda *_: np.ones(100)), out, tmp_path,
                                  {'name':'fixture', 'features':['p'], 'threshold':.5},
                                  mode=mode, threshold=cutoff)
    target = filtered_path(out) if mode == 'learned' else out
    with (gzip.open(target, 'rt') if suffix.endswith('gz') else target.open()) as handle:
        result = [line.strip().split('\t') for line in handle if not line.startswith('#')]
    assert all(r[5] == '.' for r in result)
    txattrs = [annotation.attrs(r[8], suffix.endswith('gz')) for r in result if r[2] in ('mRNA','transcript')]
    assert [a.get('learned_score') for a in txattrs] == [
        value for tid,value in [('a','0.2500'),('b','0.5000')] if tid in expected]+[None]
    with (gzip.open(out, 'rt') if suffix.endswith('gz') else out.open()) as raw:
        assert sum('learned_score' in line for line in raw) == 2
    assert len([r for r in result if r[2]=='CDS']) == len(expected)
    assert len([r for r in result if r[2]=='gene']) == 1+bool(expected)
    if expected == {'b'}:
        assert result[0][3:5] == ['30','53']
    with open(str(out)+'.filter_scores.tsv') as handle:
        audit = list(csv.DictReader(handle, delimiter='\t'))
    assert [(r['gene_id'],r['transcript_id'],r['keep']) for r in audit] == [
        ('g',t,'1') for t in ['a','b']]


def test_shared_exon_loses_only_rejected_parent():
    rows = [row('exon', 15, 25, 'ID=e;Parent=a,b')]
    result = list(scoring._scored_rows(rows, {}, {('chr','+','a'):{'gene':('chr','+','g')}},
                                       {}, {('chr','+','a')}, 0.5))
    assert result[0][8] == 'ID=e;Parent=b'
