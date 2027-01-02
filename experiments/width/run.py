from engine import model, init, step, forward, encode, mx, torch, np
import trees


def train(x, y, u, seed, limit):
    torch.manual_seed(seed)
    state = init(model(trees.width))
    z, a = encode(x)
    y = mx.array(y.astype(np.float32))
    rng = np.random.default_rng(seed)
    steps = 0
    for _ in range(10):
        order = rng.permutation(len(y)).astype(np.int32)
        for j in range(0, len(order), 512):
            i = mx.array(order[j : j + 512])
            state = step(*state, z[i], a[i], y[i])
            mx.async_eval(state)
            steps += 1
        mx.eval(state)
    pred = np.array(forward(state[0], *encode(u)))
    return pred, pred, steps


if __name__ == "__main__":
    trees.panel(trees.b.file)
    trees.b.init()
    trees.train = train
    print(mx.__version__, torch.__version__, flush=True)
    for seed in [17, 29, 43]:
        for w in [32, 80, 176, 248]:
            trees.width = w
            for m in [4, 12, 24, 36]:
                for mo in [7, 9, 11]:
                    for d in "AB":
                        trees.task((mo, d, m, seed))
