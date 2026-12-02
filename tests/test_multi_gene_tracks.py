"""Requested gene tracks retain their identity from model outputs to annotation."""

import pytest

from oriongeno.gene_tracks import track_module_name


@pytest.fixture
def empty_backbone(monkeypatch):
    pytest.importorskip("torch")
    from oriongeno.model_packages.orion_geno import modeling_orion_geno as model
    # The test configuration has zero Mamba blocks and uses PyTorch LayerNorm.
    monkeypatch.setattr(model, "_require_mamba_ssm_dependencies", lambda: None)

def small_model():
    from oriongeno.model_packages.orion_geno import OrionGenoConfig, OrionGenoForJointLabeling

    return OrionGenoForJointLabeling(OrionGenoConfig(
        d_model=16, n_layer=0, vocab_size=12, rms_norm=False, fused_add_norm=False,
        settings=dict(input_channels=5, encoder_output_channels=8, channel_growth=8,
                      feature_scales=[1, 2], decoder_channel_sizes=[16, 16, 8],
                      gene_label_count=20, repeat_label_count=2,
                      gene_tracks=[f'anno{i}' for i in range(1, 6)],
                      inference_output_heads=['gene', 'repeat']),
    )).eval()


def test_requested_subset_matches_all_outputs_and_runs_only_selected_decoders(empty_backbone):
    import torch
    model = small_model()
    tokens = torch.arange(64).remainder(4).unsqueeze(0)
    with torch.inference_mode():
        all_outputs = model(tokens, output_heads=('gene',))
    calls = []
    hooks = [getattr(model.backbone, track_module_name('decoder', i)).register_forward_hook(
        lambda module, args, output, i=i: calls.append(i)) for i in range(5)]
    with torch.inference_mode():
        selected = model(tokens, gene_tracks=['anno5', 'anno2'], output_heads=('gene',))
    for hook in hooks:
        hook.remove()
    assert calls == [4, 1]
    assert list(selected.gene_track_logits) == ['anno5', 'anno2']
    for track in selected.gene_track_logits:
        torch.testing.assert_close(selected.gene_track_logits[track], all_outputs.gene_track_logits[track])
    torch.testing.assert_close(selected.gene_logits, all_outputs.gene_track_logits['anno5'])
    with torch.inference_mode():
        repeated = model(tokens, gene_tracks=['anno5'])
        primary_repeat = model(tokens, output_heads=('repeat',))
    torch.testing.assert_close(repeated.repeat_logits, primary_repeat.repeat_logits)
    with pytest.raises(ValueError, match='unavailable'):
        model(tokens, gene_tracks=['anno6'])


def test_inference_rejects_a_missing_saved_track_classifier(tmp_path, empty_backbone):
    import torch
    from oriongeno.model_packages.orion_geno import OrionGenoForJointLabeling
    model = small_model()
    model.config.save_pretrained(tmp_path)
    state = model.state_dict()
    del state['gene_classifier5.weight']
    torch.save(state, tmp_path / 'pytorch_model.bin')
    with pytest.raises(ValueError, match='gene_classifier5.weight'):
        OrionGenoForJointLabeling.from_pretrained(tmp_path)


def test_annotation_decoder_returns_every_requested_track(monkeypatch):
    torch = pytest.importorskip("torch")
    from oriongeno.prediction_annotator import PredictionAnnotator
    monkeypatch.delenv('ORIONGENO_V3_PROB_DIR', raising=False)
    predictor = PredictionAnnotator.__new__(PredictionAnnotator)
    predictor.dual_gene_decoder = True
    predictor.gene_tracks = [f'anno{i}' for i in range(1, 6)]
    predictor.hmm = False
    raw = {track_module_name('gene', i): torch.nn.functional.one_hot(
        torch.full((1, 32), i), 20).float() for i in range(5)}
    predictor.sequence_prediction = lambda *args, **kwargs: dict(raw)
    outputs = predictor.get_prediction_outputs(torch.zeros(1, 32, 5).numpy(), batch_size=1)
    assert set(outputs) == set(raw)
    for i in range(5):
        assert (outputs[track_module_name('gene', i)] == i).all()
