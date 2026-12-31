from pilot import *

config = MuseGlimmerTextConfig(
    **(
        cfg
        | dict(
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=4,
            layer_rope_theta=cfg["layer_rope_theta"][:4],
            layer_types=cfg["layer_types"][:4],
            vocab_size=128,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=2,
        )
    )
)
config._attn_implementation = "sdpa"
net = MuseGlimmerTextModel(config).to(bf).eval()
x = []
net.layers[2].register_forward_pre_hook(lambda m, args: x.append(args[0]))
r = net(input_ids=t.tensor([[1, 2, 3]]), use_cache=True, output_hidden_states=True)
print(r.keys(), len(r.hidden_states), t.equal(x[0], r.hidden_states[2]))
print(net(input_ids=t.tensor([[2]]), cache=r.cache, use_cache=True).last_hidden_state.shape)
tok, item = prepare()
print(
    build_glimmer_stream_row(
        item,
        dict(tokens=[100, 200008], stop_type="eos"),
        eog_ids=GLIMMER_EOG_IDS,
        forbidden_ids=GLIMMER_FORBIDDEN_ANSWER_IDS,
        target_sha256="a" * 64,
        target_precision="NVFP4",
    )["stream"].keys()
)
