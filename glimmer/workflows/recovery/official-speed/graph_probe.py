import torch


class ReplayMLP:
    def __init__(self, module, x, stream, pool, counts):
        self.fallback = module.forward
        self.counts = counts
        self.x = x
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.fallback(x)
        stream.synchronize()
        with torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.y = self.fallback(x)

    def __call__(self, x):
        if x.shape != self.x.shape:
            return self.fallback(x)
        assert self.x.dtype == x.dtype and self.x.device == x.device
        self.x.copy_(x)
        self.graph.replay()
        self.counts["replays"] += 1
        return self.y.clone()


@torch.inference_mode()
def capture(net, pilot):
    stream = torch.cuda.Stream()
    x = torch.zeros((1, 1, net.config.hidden_size), device="cuda", dtype=torch.bfloat16)
    pool = torch.cuda.graph_pool_handle()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        net.layers[0].mlp(x)
    stream.synchronize()
    graphs = [ReplayMLP(layer.mlp, x, stream, pool, pilot.counts) for layer in net.layers]
    torch.cuda.current_stream().wait_stream(stream)
    return graphs
