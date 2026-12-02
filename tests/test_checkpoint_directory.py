"""Ordinary checkpoint directories carry defaults and a bound learned filter."""
import hashlib
import json

import pytest

from oriongeno import cli, prediction_runner, multi_predict
from oriongeno.checkpoint import prepare_checkpoint_args
from oriongeno.gene_filter import scoring


@pytest.fixture
def model(tmp_path, monkeypatch):
    for key in ('ORIONGENO_CHECKPOINT', 'ORIONGENO_SEQ_LEN', 'ORIONGENO_FLANK_SIZE',
                'ORIONGENO_GENE_FILTER_MODE', 'ORIONGENO_OUTPUT_GENE'):
        monkeypatch.delenv(key, raising=False)
    defaults = {'length':409600, 'flank':45200, 'gene-tracks':'anno1,anno2', 'gene-filter-mode':'learned'}
    (tmp_path/'config.json').write_text(json.dumps({'settings':{'inference_defaults':defaults}}))
    weights = tmp_path/'pytorch_model.bin'
    weights.write_bytes(b'weights-a')
    assets = tmp_path/'filter'
    assets.mkdir()
    (assets/'model.json').write_bytes(b'filter model')
    (assets/'priors.npz').write_bytes(b'priors')
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    spec = {'enabled':True, 'required':True, 'kind':'xgb_xt59_v1', 'checkpoint_sha256':sha(weights),
            'model_sha256':sha(assets/'model.json'), 'priors_sha256':sha(assets/'priors.npz')}
    (assets/'filter.json').write_text(json.dumps(spec))
    monkeypatch.setattr(scoring, 'check_dependencies', lambda:None)
    return tmp_path


@pytest.mark.parametrize('entry', ['predict', 'multi'])
def test_both_cli_entries_apply_saved_defaults(model, monkeypatch, entry):
    calls = []
    monkeypatch.setattr(prediction_runner, 'run_prediction', calls.append)
    monkeypatch.setattr(multi_predict, 'run_multi_prediction', calls.append)
    cli.main([entry, '--checkpoint', str(model), '--genome', 'input.fa', '--output', 'out.gff3'])
    args = calls[0]
    assert (args.seq_len, args.flank_size, args.gene_tracks, args.gene_filter_mode) == (409600,45200,'anno1,anno2','learned')


def test_explicit_options_beat_environment_and_saved_defaults(model, monkeypatch):
    monkeypatch.setenv('ORIONGENO_SEQ_LEN', '819200')
    args = prepare_checkpoint_args(['--checkpoint', str(model), '--length', '204800'])
    assert args[args.index('--length')+1] == '204800'
    args = prepare_checkpoint_args(['--checkpoint', str(model)])
    assert args[args.index('--length')+1] == '819200'


@pytest.mark.parametrize('mode', ['none', 'learned'])
def test_matched_filter_scores_all_modes_and_passes_threshold_to_workers(model, mode):
    from oriongeno.coding_prob_export import scoring_requested
    args = prepare_checkpoint_args(['--checkpoint', str(model), '--gene-filter-mode', mode,
                                    '--gene-filter-threshold', '0'])
    for parser in [prediction_runner.build_predict_parser(), multi_predict.build_multi_parser()]:
        parsed = parser.parse_args(args)
        assert scoring_requested(parsed) and parsed.gene_filter_threshold == 0
    child = prediction_runner.build_predict_parser().parse_args(multi_predict.build_prediction_args(parsed))
    assert child.gene_filter_mode == mode and child.gene_filter_threshold == 0
    parsed.output_gene = False
    assert not scoring_requested(parsed)


@pytest.mark.parametrize('value', ['nan', 'inf', '-0.1', '1.01'])
def test_invalid_transcript_cutoff(value):
    with pytest.raises(SystemExit):
        prediction_runner.build_predict_parser().parse_args(['--gene-filter-threshold', value])


def test_directory_filter_loads_matching_assets(model):
    assets, spec = scoring.load_embedded_filter(model)
    assert assets == model/'filter'
    assert spec['kind'] == 'xgb_xt59_v1'


@pytest.mark.parametrize('name', ['pytorch_model.bin', 'filter/model.json', 'filter/priors.npz'])
def test_directory_filter_rejects_changed_weights_or_assets(model, name):
    (model/name).write_bytes(b'changed')
    with pytest.raises(ValueError, match='does not match|checksum mismatch'):
        scoring.load_embedded_filter(model)


def test_checkpoint_argument_rejects_weight_file(model):
    with pytest.raises(ValueError, match="lineage directory"):
        prepare_checkpoint_args(["--checkpoint", str(model / "pytorch_model.bin")])


def test_directory_rejects_unknown_inference_defaults(model):
    (model/'config.json').write_text(json.dumps({'settings':{'inference_defaults':{'unknown':1}}}))
    with pytest.raises(ValueError, match='Unsupported checkpoint inference option'):
        prepare_checkpoint_args(['--checkpoint', str(model)])
