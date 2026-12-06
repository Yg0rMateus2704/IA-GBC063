"""
Controle adaptativo de semáforos com PPO (Proximal Policy Optimization) em NumPy puro.

HIPÓTESES DO AMBIENTE (o código DQN original não estava disponível; os itens abaixo
não constavam no enunciado e foram fixados aqui. Ajuste-os para igualar ao seu DQN):
  - YELLOW = 3 s, MIN_GREEN = 10 s, MAX_GREEN = 60 s
  - Capacidade de descarga: 0.7 veículo/s por via com sinal verde (Bernoulli por segundo)
  - 3% dos veículos que chegam são de emergência e furam a fila (prioridade no atendimento)
  - Fixo: 30 s de verde por fase (+ amarelo), dentro do mesmo ambiente

Uso:  python ppo_semaforo.py                (8000 episódios, 100 de avaliação)
      python ppo_semaforo.py --episodes 500 (teste rápido)
"""
import argparse
import numpy as np

# ---------------------------------------------------------------- Parâmetros
T_EPISODE = 360
YELLOW, MIN_GREEN, MAX_GREEN = 3, 10, 60
SERVICE_P, P_EMERG, EMERG_LIMIT = 0.7, 0.03, 30
ALPHA, BETA, GAMMA_SWITCH, DELTA, EPS_EMERGENCY = 0.002, 0.035, 0.50, 1.00, 3.0
SCENARIOS = {
    "Cenário 1 - Balanceado":    [0.20, 0.20, 0.24, 0.24],   # N, S, L, O
    "Cenário 2 - Desbalanceado": [0.40, 0.40, 0.10, 0.10],
}
PHASE_DIRS = {0: (0, 1), 1: (2, 3)}   # fase 0: Norte/Sul; fase 1: Leste/Oeste
SEED = 7
TRAIN_SEED_BASE, EVAL_SEED_BASE = 1_000_000, 90_000_000   # faixas disjuntas
STATE_DIM, N_ACTIONS = 14, 3

# PPO
GAMMA, LR = 0.95, 1e-3
CLIP, GAE_LAMBDA, EPOCHS, MINIBATCH = 0.2, 0.95, 4, 128
ENT_COEF, VF_COEF, MAX_GRAD_NORM = 0.01, 0.5, 0.5
EPISODES_PER_UPDATE = 8


# ---------------------------------------------------------------- Ambiente
class TrafficEnv:
    """Cruzamento de 4 vias. Ações: 0 = +5 s de verde, 1 = trocar fase (amarelo), 2 = +10 s."""

    def __init__(self, probs):
        self.p = np.array(probs)

    def reset(self, seed):
        # Números aleatórios pré-sorteados por segundo => semente igual dá chegadas
        # e "sorte de atendimento" idênticas, independentemente da política (pareamento).
        rng = np.random.default_rng(seed)
        self.arr_u = rng.random((T_EPISODE, 4))
        self.emg_u = rng.random((T_EPISODE, 4))
        self.srv_u = rng.random((T_EPISODE, 4))
        self.t, self.phase, self.green = 0, 0, 0
        self.q = [[] for _ in range(4)]          # cada item: [t_chegada, emergência]
        self.sum_arr = np.zeros(4)               # soma dos t_chegada (espera total em O(1))
        self.stat = dict(queue=0.0, wait=0.0, served=0, switches=0)
        return self.state()

    def _advance(self, n, serve):
        served = 0
        for _ in range(min(n, T_EPISODE - self.t)):
            t = self.t
            for d in range(4):
                if self.arr_u[t, d] < self.p[d]:
                    self.q[d].append([t, self.emg_u[t, d] < P_EMERG])
                    self.sum_arr[d] += t
            if serve:
                for d in PHASE_DIRS[self.phase]:
                    if self.q[d] and self.srv_u[t, d] < SERVICE_P:
                        # emergência é atendida primeiro; senão FIFO
                        i = next((k for k, v in enumerate(self.q[d]) if v[1]), 0)
                        self.sum_arr[d] -= self.q[d].pop(i)[0]
                        served += 1
            self.t += 1
            lens = np.array([len(x) for x in self.q])
            self.stat["queue"] += lens.sum()
            self.stat["wait"] += (lens * self.t - self.sum_arr).sum()
        return served

    def waits(self):
        return np.array([self.t - x[0][0] if x else 0.0 for x in self.q])  # mais antigo = índice 0

    def n_emerg_late(self):
        return sum(1 for d in range(4) for v in self.q[d] if v[1] and self.t - v[0] > EMERG_LIMIT)

    def state(self):
        q = np.array([len(x) for x in self.q], float)
        emerg = np.array([float(any(v[1] for v in x)) for x in self.q])
        return np.concatenate([np.minimum(q / 30, 2), np.minimum(self.waits() / 60, 2),
                               [self.phase, self.green / MAX_GREEN], emerg])

    def mask(self):
        m = np.ones(N_ACTIONS, bool)
        m[0] = self.green + 5 <= MAX_GREEN
        m[2] = self.green + 10 <= MAX_GREEN
        m[1] = self.green >= MIN_GREEN      # só troca após o verde mínimo
        return m

    def step(self, a):
        switched = 0
        if a == 1:                           # amarelo: ninguém é atendido
            served = self._advance(YELLOW, serve=False)
            self.phase ^= 1
            self.green, switched = 0, 1
        else:
            inc = 5 if a == 0 else 10
            served = self._advance(inc, serve=True)
            self.green += inc
        q = np.array([len(x) for x in self.q])
        wait_total = (q * self.t - self.sum_arr).sum()
        r = (-ALPHA * wait_total - BETA * q.sum() - GAMMA_SWITCH * switched
             + DELTA * served - EPS_EMERGENCY * self.n_emerg_late())
        self.stat["served"] += served
        self.stat["switches"] += switched
        return self.state(), r, self.t >= T_EPISODE


# ---------------------------------------------------------------- Redes (NumPy)
class MLP:
    """MLP 14-64-64-out com tanh e backprop manual."""

    def __init__(self, out_dim, out_scale, rng, hidden=64):
        dims = [STATE_DIM, hidden, hidden, out_dim]
        self.W = [rng.normal(0, np.sqrt(2 / i), (i, o)) for i, o in zip(dims[:-1], dims[1:])]
        self.W[-1] *= out_scale / np.sqrt(2 / hidden)
        self.b = [np.zeros(o) for o in dims[1:]]

    def forward(self, x):
        self.x = x
        self.h1 = np.tanh(x @ self.W[0] + self.b[0])
        self.h2 = np.tanh(self.h1 @ self.W[1] + self.b[1])
        return self.h2 @ self.W[2] + self.b[2]

    def backward(self, dout):
        gW2, gb2 = self.h2.T @ dout, dout.sum(0)
        d2 = (dout @ self.W[2].T) * (1 - self.h2 ** 2)
        gW1, gb1 = self.h1.T @ d2, d2.sum(0)
        d1 = (d2 @ self.W[1].T) * (1 - self.h1 ** 2)
        gW0, gb0 = self.x.T @ d1, d1.sum(0)
        return [gW0, gW1, gW2, gb0, gb1, gb2]

    def params(self):
        return self.W + self.b


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads, max_norm):
        norm = np.sqrt(sum((g ** 2).sum() for g in grads))
        if norm > max_norm:
            grads = [g * max_norm / norm for g in grads]
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh, vh = self.m[i] / (1 - 0.9 ** self.t), self.v[i] / (1 - 0.999 ** self.t)
            self.p[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def masked_softmax(logits, mask):
    z = np.where(mask, logits, -1e9)              # ação inválida => probabilidade 0
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z) * mask
    return e / e.sum(-1, keepdims=True)


class Actor(MLP):
    def __init__(self, rng):
        super().__init__(N_ACTIONS, 0.01, rng)    # saída pequena => política inicial ~uniforme

    def probs(self, s, mask):
        return masked_softmax(self.forward(s), mask)


class Critic(MLP):
    def __init__(self, rng):
        super().__init__(1, 1.0, rng)

    def value(self, s):
        return self.forward(s)[..., 0]


# ---------------------------------------------------------------- Agente PPO
class PPOAgent:
    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)
        self.actor, self.critic = Actor(self.rng), Critic(self.rng)
        self.opt_a = Adam(self.actor.params(), LR)
        self.opt_c = Adam(self.critic.params(), LR)

    def act(self, s, mask, greedy=False):
        p = self.actor.probs(s[None], mask[None])[0]
        a = int(np.argmax(p)) if greedy else int(self.rng.choice(N_ACTIONS, p=p))
        return a, float(np.log(max(p[a], 1e-12))), float(self.critic.value(s[None])[0])

    @staticmethod
    def gae(r, v):
        """GAE(lambda) de um episódio; valor após o fim do episódio = 0."""
        adv, last = np.zeros(len(r)), 0.0
        for t in reversed(range(len(r))):
            nv = v[t + 1] if t + 1 < len(r) else 0.0
            delta = r[t] + GAMMA * nv - v[t]
            last = delta + GAMMA * GAE_LAMBDA * last
            adv[t] = last
        return adv, adv + np.asarray(v)

    def update(self, batch, lr):
        S, A, LP, MK, ADV, RET = batch
        self.opt_a.lr = self.opt_c.lr = lr
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n = len(S)
        for _ in range(EPOCHS):
            idx = self.rng.permutation(n)
            for i in range(0, n, MINIBATCH):
                b = idx[i:i + MINIBATCH]
                B = len(b)
                # ---- Actor: clipped surrogate + bônus de entropia
                p = self.actor.probs(S[b], MK[b])
                logp_all = np.log(np.maximum(p, 1e-12))
                logp = logp_all[np.arange(B), A[b]]
                ratio = np.exp(logp - LP[b])
                adv = ADV[b]
                active = ((adv >= 0) & (ratio < 1 + CLIP)) | ((adv < 0) & (ratio > 1 - CLIP))
                dlogp = np.where(active, -adv * ratio, 0.0)           # d(-surrogate)/d logp
                onehot = np.eye(N_ACTIONS)[A[b]]
                dz = dlogp[:, None] * (onehot - p)                    # d logp / d logits
                H = -(p * logp_all).sum(1, keepdims=True)
                dz += ENT_COEF * p * (logp_all + H)                   # -ENT_COEF * dH/dz
                self.opt_a.step(self.actor.backward(dz / B), MAX_GRAD_NORM)
                # ---- Critic: erro quadrático
                v = self.critic.value(S[b])
                dv = VF_COEF * (v - RET[b])[:, None] / B
                self.opt_c.step(self.critic.backward(dv), MAX_GRAD_NORM)


# ---------------------------------------------------------------- Treino / avaliação
def run_episode(env, seed, policy):
    s, done, total = env.reset(seed), False, 0.0
    while not done:
        s, r, done = env.step(policy(s, env))
        total += r
    st = env.stat
    return dict(reward=total, queue=st["queue"] / T_EPISODE, wait=st["wait"] / T_EPISODE,
                served=st["served"], switches=st["switches"])


def train(env, n_episodes, log_every=500):
    agent = PPOAgent()
    n_updates = max(1, n_episodes // EPISODES_PER_UPDATE)
    buf, rets, upd = [], [], 0
    for ep in range(n_episodes):
        s, done, tot = env.reset(TRAIN_SEED_BASE + ep), False, 0.0
        ES, EA, ELP, EM, ER, EV = [], [], [], [], [], []
        while not done:
            m = env.mask()
            a, lp, v = agent.act(s, m)
            s2, r, done = env.step(a)
            ES.append(s); EA.append(a); ELP.append(lp); EM.append(m); ER.append(r); EV.append(v)
            s, tot = s2, tot + r
        adv, ret = agent.gae(ER, EV)
        buf.append((np.array(ES), np.array(EA), np.array(ELP), np.array(EM), adv, ret))
        rets.append(tot)
        if len(buf) == EPISODES_PER_UPDATE:
            batch = [np.concatenate([b[i] for b in buf]) for i in range(6)]
            lr = LR * (1 - 0.9 * upd / n_updates)       # decaimento linear até 10%
            agent.update(batch, lr)
            buf, upd = [], upd + 1
        if (ep + 1) % log_every == 0:
            print(f"   ep {ep + 1:5d} | recompensa média (últimos {log_every}): {np.mean(rets[-log_every:]):8.2f}")
    return agent


def evaluate(env, agent, n_eval):
    """PPO (guloso) e tempo fixo enfrentam exatamente as mesmas sementes."""
    ppo_pol = lambda s, e: agent.act(s, e.mask(), greedy=True)[0]
    fixed_pol = lambda s, e: 1 if e.green >= 30 else 0       # 30 s por fase
    keys = ["reward", "queue", "wait", "served", "switches"]
    res = {"ppo": {k: [] for k in keys}, "fixo": {k: [] for k in keys}}
    for i in range(n_eval):
        seed = EVAL_SEED_BASE + i
        for name, pol in (("ppo", ppo_pol), ("fixo", fixed_pol)):
            out = run_episode(env, seed, pol)
            for k in keys:
                res[name][k].append(out[k])
    return {n: {k: np.array(v) for k, v in d.items()} for n, d in res.items()}


def report(name, res):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
    print(f"{'Indicador':<34}{'PPO':>14}{'Tempo fixo':>14}")
    for k, lab in [("reward", "Recompensa total média"), ("queue", "Tamanho médio das filas"),
                   ("wait", "Espera acumulada média (s)"), ("served", "Veículos atendidos/episódio"),
                   ("switches", "Trocas de fase/episódio")]:
        print(f"{lab:<34}{res['ppo'][k].mean():>14.2f}{res['fixo'][k].mean():>14.2f}")
    d = res["ppo"]["reward"] - res["fixo"]["reward"]
    n, se = len(d), d.std(ddof=1) / np.sqrt(len(d))
    lo, hi = d.mean() - 1.96 * se, d.mean() + 1.96 * se
    print(f"\nDiferença pareada de recompensa (PPO - fixo): {d.mean():.2f}")
    print(f"Erro-padrão: {se:.2f} | IC 95%: [{lo:.2f}, {hi:.2f}]")
    print(f"Episódios em que PPO > fixo: {(d > 0).sum()}/{n}")
    verdict = ("SUPERIOR ao tempo fixo" if lo > 0 else
               "INFERIOR ao tempo fixo" if hi < 0 else "estatisticamente EQUIVALENTE ao tempo fixo")
    print(f"Conclusão: o PPO foi {verdict} (IC 95% {'' if lo <= 0 <= hi else 'não '}contém zero).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=8000)
    ap.add_argument("--eval-episodes", type=int, default=100)
    a = ap.parse_args()
    for name, probs in SCENARIOS.items():
        print(f"\nTreinando PPO — {name}")
        env = TrafficEnv(probs)
        agent = train(env, a.episodes, log_every=max(1, a.episodes // 8))
        report(name, evaluate(env, agent, a.eval_episodes))


if __name__ == "__main__":
    main()
