"""Automated validation suite for OOADTutorGPT architecture, masking, weight tying, and tokenizer."""

from pathlib import Path
import numpy as np
import pytest
import tensorflow as tf

from src.data.train_tokenizer import OOADTokenizer
from src.model.language_model import OOADTutorGPT, build_ooad_tutor_model
from src.training.losses import masked_sparse_cross_entropy
from src.utils import configure_gpu, load_config, set_global_seed


@pytest.fixture(scope="module")
def cfg():
    configure_gpu(verbose=False)
    set_global_seed(42)
    return load_config("configs/project_config.json")


@pytest.fixture(scope="module")
def model(cfg):
    return build_ooad_tutor_model(cfg)


def test_1_model_instantiation(model):
    assert isinstance(model, OOADTutorGPT)
    assert model.num_layers == 5
    assert model.num_heads == 4
    assert model.d_model == 256
    assert model.d_ff == 1024
    assert model.context_length == 512
    assert model.vocab_size == 6000


def test_2_exact_parameter_count(model):
    bd = model.parameter_breakdown()
    assert bd["token_embeddings"] == 6000 * 256 == 1_536_000
    assert bd["position_embeddings"] == 512 * 256 == 131_072
    for blk in bd["blocks"]:
        assert blk["ln1"] == 512
        assert blk["attention"] == 263_168
        assert blk["ln2"] == 512
        assert blk["ffn"] == 525_568
        assert blk["total"] == 789_760
    assert bd["blocks_total"] == 3_948_800
    assert bd["final_ln"] == 512
    assert bd["tied_output_head"] == 0
    assert bd["total_params"] == 5_616_384
    assert model.count_params() == 5_616_384


def test_3_output_tensor_dimensions(model):
    x = tf.random.uniform((2, 17), maxval=6000, dtype=tf.int32)
    logits = model(x, training=False)
    assert logits.shape == (2, 17, 6000)
    assert logits.dtype == tf.float32


def test_4_causal_masking(model):
    seq_a = np.array([[10, 25, 42, 77, 99, 120, 240, 360]], dtype=np.int32)
    seq_b = np.array([[10, 25, 42, 77, 99, 555, 888, 999]], dtype=np.int32)

    logits_a = model(tf.constant(seq_a), training=False).numpy()
    logits_b = model(tf.constant(seq_b), training=False).numpy()

    np.testing.assert_allclose(logits_a[:, :5, :], logits_b[:, :5, :], atol=1e-6, rtol=1e-6)
    assert np.max(np.abs(logits_a[:, 5:, :] - logits_b[:, 5:, :])) > 1e-4


def test_5_padding_and_loss_masking():
    targets_1 = tf.constant([[5, 10, 15, 0]], dtype=tf.int32)
    targets_2 = tf.constant([[5, 10, 15, 19]], dtype=tf.int32)
    logits_1 = tf.random.normal((1, 4, 20), seed=1)
    logits_2 = tf.concat([logits_1[:, :3, :], tf.random.normal((1, 1, 20), seed=2)], axis=1)
    mask = tf.constant([[1.0, 1.0, 1.0, 0.0]], dtype=tf.float32)

    loss_1 = masked_sparse_cross_entropy(targets_1, logits_1, mask).numpy()
    loss_2 = masked_sparse_cross_entropy(targets_2, logits_2, mask).numpy()
    assert np.isclose(loss_1, loss_2, atol=1e-7)


def test_6_weight_tying(model):
    vocab_sized_vars = [
        v for v in model.trainable_variables if tuple(v.shape) in ((6000, 256), (256, 6000))
    ]
    assert len(vocab_sized_vars) == 1
    assert vocab_sized_vars[0] is model.embedding.token_emb.embeddings

    x = tf.constant([[2, 45, 120, 3]], dtype=tf.int32)
    h = model.embedding(x, training=False)
    for blk in model.blocks:
        h = blk(h, training=False)
    h = model.final_ln(h)
    expected_logits = tf.matmul(h, model.embedding.token_emb.embeddings, transpose_b=True)
    actual_logits = model(x, training=False)
    np.testing.assert_allclose(actual_logits.numpy(), expected_logits.numpy(), atol=1e-6)


def test_7_8_9_gradients_step_and_no_nan(cfg):
    m = build_ooad_tutor_model(cfg)
    opt = tf.keras.optimizers.AdamW(learning_rate=3e-4, weight_decay=0.05)
    x = tf.random.uniform((2, 16), maxval=6000, dtype=tf.int32)
    y = tf.random.uniform((2, 16), maxval=6000, dtype=tf.int32)
    mask = tf.ones((2, 16), dtype=tf.float32)

    w_before = m.embedding.token_emb.embeddings.numpy().copy()
    with tf.GradientTape() as tape:
        logits = m(x, training=True)
        loss = masked_sparse_cross_entropy(y, logits, mask)
    assert np.isfinite(float(loss.numpy()))

    grads = tape.gradient(loss, m.trainable_variables)
    assert all(g is not None for g in grads)
    assert all(np.all(np.isfinite(tf.convert_to_tensor(g).numpy())) for g in grads)

    opt.apply_gradients(zip(grads, m.trainable_variables))
    w_after = m.embedding.token_emb.embeddings.numpy()
    assert not np.allclose(w_before, w_after)


def test_10_checkpoint_save_and_reload(tmp_path, cfg):
    m1 = build_ooad_tutor_model(cfg)
    x = tf.constant([[2, 11, 22, 33, 3]], dtype=tf.int32)
    logits_before = m1(x, training=False).numpy()

    ckpt_path = tmp_path / "test_model.weights.h5"
    m1.save_weights(str(ckpt_path))

    m2 = build_ooad_tutor_model(cfg)
    m2.load_weights(str(ckpt_path))
    logits_after = m2(x, training=False).numpy()

    np.testing.assert_allclose(logits_before, logits_after, atol=1e-6)
    assert m2.count_params() == 5_616_384


def test_11_tokenizer_encode_decode():
    tok_path = Path("tokenizer/tokenizer.model")
    assert tok_path.exists()
    tok = OOADTokenizer(tok_path)
    assert tok.vocab_size == 6000
    assert tok.pad_id == 0
    assert tok.unk_id == 1
    assert tok.bos_id == 2
    assert tok.eos_id == 3

    for phrase in [
        "Object-oriented modeling",
        "Encapsulation",
        "Inheritance",
        "Polymorphism",
        "Class diagrams",
        "State diagrams",
        "Sequence diagrams",
        "Aggregation",
        "Use cases",
        "Domain analysis",
    ]:
        ids = tok.encode(phrase)
        assert tok.unk_id not in ids
        assert tok.decode(ids) == phrase


def test_12_max_context_enforcement(model):
    too_long = tf.zeros((1, 513), dtype=tf.int32)
    with pytest.raises((ValueError, tf.errors.InvalidArgumentError)):
        model(too_long, training=False)
