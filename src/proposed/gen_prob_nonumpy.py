# gen_prob_review.py と同じ木生成規則の標準ライブラリ版 (numpy不要, seed指定可).
# 使い方: python3 gen_prob_nonumpy.py -d 5 -k 4 -p 0.8 -v 0.6 -s 1 -o prob.txt
import argparse, random

ap = argparse.ArgumentParser()
ap.add_argument('-d', type=int, default=2)
ap.add_argument('-k', type=int, default=3)
ap.add_argument('-p', type=float, default=0.5)
ap.add_argument('-v', '--value', type=float, default=0.6)
ap.add_argument('-t', '--theta', type=float, default=0.5)
ap.add_argument('-s', '--seed', type=int, default=0)
ap.add_argument('-o', '--out', type=str, default='prob.txt')
a = ap.parse_args()
rng = random.Random(a.seed)
answer = 'win' if a.value >= 0.5 else 'lose'

queue = [(0, 0, a.value, -1)]  # id, depth, value, parent
nodes = []
next_id = 1
while queue:
    nid, depth, value, parent = queue.pop(0)
    is_max = (depth % 2 == 0)
    children = []
    if depth < a.d and rng.random() < a.p:
        for i in range(rng.randint(2, a.k - 1)):
            if i == 0:
                cv = value
            elif i == 1 and depth == 0:
                pass  # 元実装と同じ: 直前の値を再利用
            elif not is_max:
                cv = rng.uniform(value, 1)
            else:
                cv = rng.uniform(0, value)
            children.append(next_id)
            queue.append((next_id, depth + 1, cv, nid))
            next_id += 1
    nodes.append((nid, depth, is_max, value, parent, children))

with open(a.out, 'w') as f:
    f.write(f"[size]\n{next_id}\n[answer]\n{a.theta}\n{answer}\n[nodes]\n")
    for nid, depth, is_max, value, parent, ch in nodes:
        f.write(f"{nid} {depth} {'true' if not ch else 'false'} {'MAX' if is_max else 'MIN'} {value} {parent} {len(ch)}\n")
        f.write(' '.join(map(str, ch)) + '\n')
    f.write("end\n")
