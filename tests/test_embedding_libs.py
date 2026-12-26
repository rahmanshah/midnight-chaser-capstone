"""Runs agent/embedding.py with the real tokenizers and onnxruntime libraries and a tiny stand-in model, so that an
incompatible library version fails here rather than in the deployed app. Skipped where those libraries are missing."""
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")
onnx = pytest.importorskip("onnx")

from onnx import TensorProto, helper  # noqa: E402

from agent import embedding  # noqa: E402


def test_real_libraries_load_tokenize_truncate_and_embed(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok = Tokenizer(WordLevel({"[UNK]": 0, "new": 1, "year": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))

    # "model": the hidden state of each token is [id, 1]
    nodes = [helper.make_node("Cast", ["input_ids"], ["f"], to=TensorProto.FLOAT),
             helper.make_node("Unsqueeze", ["f", "axis"], ["ids3"]),
             helper.make_node("ConstantOfShape", ["shape"], ["zero"], value=helper.make_tensor("v", TensorProto.FLOAT, [1], [0.0])),
             helper.make_node("Add", ["ids3", "one"], ["plus"]),
             helper.make_node("Sub", ["plus", "ids3"], ["ones"]),
             helper.make_node("Concat", ["ids3", "ones"], ["last_hidden_state"], axis=2)]
    value = lambda name, shape, kind=TensorProto.INT64: helper.make_tensor_value_info(name, kind, shape)  # noqa: E731
    graph = helper.make_graph(
        nodes, "tiny", [value("input_ids", [None, None]), value("attention_mask", [None, None])],
        [value("last_hidden_state", [None, None, 2], TensorProto.FLOAT)],
        initializer=[helper.make_tensor("axis", TensorProto.INT64, [1], [2]),
                     helper.make_tensor("shape", TensorProto.INT64, [1], [1]),
                     helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(tmp_path / "model.onnx"))

    files = {"tokenizer.json": tmp_path / "tokenizer.json", "onnx/model.onnx": tmp_path / "model.onnx"}
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name: str(files[name]))
    monkeypatch.setattr(embedding, "MAX_TOKENS", 4)
    embedding._model.cache_clear()
    try:
        vec = embedding.embed("new year " * 50)  # longer than the limit: must be cut to 4 tokens, not fail
        assert vec == pytest.approx([1.5 / 3.25 ** 0.5, 1 / 3.25 ** 0.5])  # mean of ids 1,2,1,2 = 1.5, then normalised
    finally:
        embedding._model.cache_clear()
