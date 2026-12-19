# 不要な頂点・辺を削除する
#   1. 座標が完全一致する重複頂点を統合する（最初に1回だけ）
#   2. 不要な頂点（接続辺がちょうど2本で直線上の頂点）の削除と、
#      不要な辺（ちょうど2面に共有され、2面が同一平面の辺）の削除を繰り返す
# 対象: 選択オブジェクトのみ
# UV・頂点カラー・マテリアル境界は無視する（マテリアル自体は片方の面から引き継ぐ）
# 部分的にだけ接する面（辺が1面にしか属していない場合）は対象外

import math

# 閾値（度）。直線・同一平面とみなす角度の許容差
ANGLE_TOL_DEG = 0.1

# 外積の長さがこれ以下の頂点は、法線のサンプルから除外する
CROSS_LENGTH_MIN = 0.001

# 法線の標準偏差がこれを超える面は、平面とはみなさない
NORMAL_STD_MAX = 0.1


def get_target_object(doc):
    idx = doc.currentObjectIndex
    if 0 <= idx < doc.numObject:
        return doc.object[idx]
    return None


def clean_index(index):
    # 同じ頂点が連続する場合は詰める
    cleaned = []
    for i in index:
        if not cleaned or cleaned[-1] != i:
            cleaned.append(i)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def pos(obj, vi):
    p = obj.vertex[vi].getPos()
    return (p.x, p.y, p.z)


def merge_duplicate_vertices(obj):
    # 座標が完全一致する頂点を、最初に現れた頂点に統合する
    # 戻り値: 統合して消えた重複頂点の数
    canonical = {}
    replace = {}
    for vi in range(obj.numVertex):
        vert = obj.vertex[vi]
        if vert is None:
            continue
        key = pos(obj, vi)
        if key in canonical:
            replace[vi] = canonical[key]
        else:
            canonical[key] = vi

    if not replace:
        return 0

    old_faces = []
    for fi in range(obj.numFace):
        face = obj.face[fi]
        if face is None:
            continue
        index = list(face.index)
        if not any(i in replace for i in index):
            continue
        old_faces.append(fi)
        new_index = clean_index([replace.get(i, i) for i in index])
        # 2頂点以下になる面は作り直さない（削除のみ）
        # 同じ頂点が2回現れる面は異常な面として無視する
        if len(new_index) >= 3 and len(set(new_index)) == len(new_index):
            new_fi = obj.addFace(new_index)
            obj.face[new_fi].material = face.material

    for fi in sorted(old_faces, reverse=True):
        obj.deleteFace(fi, 1)

    return len(replace)


def find_vertex_candidate(obj):
    # 面の周回から、各頂点の隣接頂点を集める
    neighbors = {}
    for fi in range(obj.numFace):
        face = obj.face[fi]
        if face is None:
            continue
        index = list(face.index)
        n = len(index)
        for i in range(n):
            a = index[i]
            b = index[(i + 1) % n]
            if a == b:
                continue
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)

    for vi, nb in neighbors.items():
        if len(nb) != 2:
            continue
        a, b = tuple(nb)
        if obj.vertex[vi] is None or obj.vertex[a] is None or obj.vertex[b] is None:
            continue
        p = pos(obj, vi)
        pa = pos(obj, a)
        pb = pos(obj, b)
        ax, ay, az = pa[0] - p[0], pa[1] - p[1], pa[2] - p[2]
        bx, by, bz = pb[0] - p[0], pb[1] - p[1], pb[2] - p[2]
        la = math.sqrt(ax * ax + ay * ay + az * az)
        lb = math.sqrt(bx * bx + by * by + bz * bz)
        if la == 0.0 or lb == 0.0:
            continue
        cosang = (ax * bx + ay * by + az * bz) / (la * lb)
        cosang = max(-1.0, min(1.0, cosang))
        angle = math.degrees(math.acos(cosang))
        if abs(180.0 - angle) <= ANGLE_TOL_DEG:
            return vi
    return None


def delete_vertex(obj, vi):
    vert = obj.vertex[vi]
    face_indices = list(vert.faces)

    for fi in face_indices:
        face = obj.face[fi]
        if face is None:
            continue
        new_index = clean_index([i for i in face.index if i != vi])
        if len(new_index) >= 3:
            new_fi = obj.addFace(new_index)
            obj.face[new_fi].material = face.material

    for fi in sorted(face_indices, reverse=True):
        obj.deleteFace(fi, 1)


def face_normal(obj, index):
    # Newell法による法線。面が平面でない場合は近似になる
    nx = ny = nz = 0.0
    n = len(index)
    for i in range(n):
        p = pos(obj, index[i])
        q = pos(obj, index[(i + 1) % n])
        nx += (p[1] - q[1]) * (p[2] + q[2])
        ny += (p[2] - q[2]) * (p[0] + q[0])
        nz += (p[0] - q[0]) * (p[1] + q[1])
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length == 0.0:
        return None
    return (nx / length, ny / length, nz / length)


def largest_eigenpair(matrix):
    # 対称行列の最大固有値と、それに対応する固有ベクトルを
    # Jacobi法で求める
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(50):
        # 非対角成分のうち絶対値が最大のものを探す
        p, q, largest = 0, 1, abs(a[0][1])
        if abs(a[0][2]) > largest:
            p, q, largest = 0, 2, abs(a[0][2])
        if abs(a[1][2]) > largest:
            p, q, largest = 1, 2, abs(a[1][2])
        if largest < 1e-15:
            break
        if a[p][p] == a[q][q]:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], a[p][p] - a[q][q])
        c = math.cos(theta)
        s = math.sin(theta)
        for k in range(3):
            akp = a[k][p] * c - a[k][q] * s
            akq = a[k][p] * s + a[k][q] * c
            a[k][p] = akp
            a[k][q] = akq
        for k in range(3):
            apk = a[p][k] * c - a[q][k] * s
            aqk = a[p][k] * s + a[q][k] * c
            a[p][k] = apk
            a[q][k] = aqk
        for k in range(3):
            vkp = v[k][p] * c - v[k][q] * s
            vkq = v[k][p] * s + v[k][q] * c
            v[k][p] = vkp
            v[k][q] = vkq
    i = max(range(3), key=lambda k: a[k][k])
    vector = (v[0][i], v[1][i], v[2][i])
    length = math.sqrt(sum(x * x for x in vector))
    if length == 0.0:
        return None, None
    return a[i][i], tuple(x / length for x in vector)


def face_planar_normal(obj, fi, cache):
    # 面の平面の度合いを評価し、ほぼ平面とみなせる場合に法線を返す。
    # 平面とはみなせない場合は None を返す。
    # 各頂点 B について、法線 AB x BC をサンプルとし、
    # その長さを重みとして、向きのない軸としての分散を求める。
    if fi in cache:
        return cache[fi]
    index = list(obj.face[fi].index)
    n = len(index)
    matrix = [[0.0] * 3 for _ in range(3)]
    total_weight = 0.0
    signed = [0.0, 0.0, 0.0]
    for i in range(n):
        pa = pos(obj, index[i - 1])
        pb = pos(obj, index[i])
        pc = pos(obj, index[(i + 1) % n])
        ab = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        bc = (pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2])
        cross = (ab[1] * bc[2] - ab[2] * bc[1],
                 ab[2] * bc[0] - ab[0] * bc[2],
                 ab[0] * bc[1] - ab[1] * bc[0])
        length = math.sqrt(sum(x * x for x in cross))
        if length <= CROSS_LENGTH_MIN:
            continue
        unit = tuple(x / length for x in cross)
        for r in range(3):
            signed[r] += cross[r]
            for c_ in range(3):
                matrix[r][c_] += length * unit[r] * unit[c_]
        total_weight += length
    result = None
    if total_weight > 0.0:
        for r in range(3):
            for c_ in range(3):
                matrix[r][c_] /= total_weight
        eigenvalue, normal = largest_eigenpair(matrix)
        if eigenvalue is not None:
            variance = max(0.0, 1.0 - eigenvalue)
            if math.sqrt(variance) <= NORMAL_STD_MAX:
                # 法線の向きは頂点の順番に合わせる
                dot = sum(normal[r] * signed[r] for r in range(3))
                if dot < 0.0:
                    normal = tuple(-x for x in normal)
                if dot != 0.0:
                    result = normal
    cache[fi] = result
    return result

def chain(index, start, end):
    # indexを周回して start から end までの頂点列を返す（両端を含む）
    i = index.index(start)
    result = []
    while True:
        v = index[i % len(index)]
        result.append(v)
        if v == end:
            return result
        i += 1


def find_edge_candidate(obj):
    # 辺 -> [(面番号, 始点, 終点), ...]
    edges = {}
    for fi in range(obj.numFace):
        face = obj.face[fi]
        if face is None:
            continue
        index = list(face.index)
        n = len(index)
        for i in range(n):
            a = index[i]
            b = index[(i + 1) % n]
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            edges.setdefault(key, []).append((fi, a, b))

    cache = {}
    for (a, b), uses in edges.items():
        if len(uses) != 2:
            continue
        (f1, a1, b1), (f2, a2, b2) = uses
        if f1 == f2:
            continue
        # 2面で辺の向きが同じ場合は、片方が裏返っているので対象外
        if a1 == a2:
            continue
        index1 = list(obj.face[f1].index)
        index2 = list(obj.face[f2].index)
        n1 = face_planar_normal(obj, f1, cache)
        n2 = face_planar_normal(obj, f2, cache)
        if n1 is None or n2 is None:
            continue
        dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
        dot = max(-1.0, min(1.0, dot))
        angle = math.degrees(math.acos(dot))
        if angle > ANGLE_TOL_DEG:
            continue
        # 辺 a1->b1 を境に2面を繋いだ輪郭
        merged = chain(index1, b1, a1) + chain(index2, b2, a2)[1:-1]
        merged = clean_index(merged)
        # 同じ頂点が2回現れる形（穴のある形など）は統合しない
        if len(merged) < 3 or len(set(merged)) != len(merged):
            continue
        return (f1, f2, merged)
    return None


def delete_edge(obj, candidate):
    f1, f2, merged = candidate
    material = obj.face[f1].material
    new_fi = obj.addFace(merged)
    obj.face[new_fi].material = material
    for fi in sorted([f1, f2], reverse=True):
        obj.deleteFace(fi, 1)


def collect_edges(obj):
    edges = {}
    for fi in range(obj.numFace):
        face = obj.face[fi]
        if face is None:
            continue
        index = list(face.index)
        n = len(index)
        for i in range(n):
            a = index[i]
            b = index[(i + 1) % n]
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            edges.setdefault(key, []).append((fi, a, b))
    return edges


def is_coplanar(obj, f1, f2, cache):
    n1 = face_planar_normal(obj, f1, cache)
    n2 = face_planar_normal(obj, f2, cache)
    if n1 is None or n2 is None:
        return False
    dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot)) <= ANGLE_TOL_DEG

def find_region_candidate(obj):
    # 同一平面の辺で繋がった面の集まりを探し、外周が単純な輪郭1つに
    # なる場合は、その集まり全体を1面に置き換える。
    # 2面ずつ統合すると、統合後の面が隣の面と辺以外の頂点も共有して
    # しまい、途中で統合できなくなる場合があるため。
    edges = collect_edges(obj)
    cache = {}
    adjacency = {}
    internal = {}
    for key, uses in edges.items():
        if len(uses) != 2:
            continue
        (f1, a1, b1), (f2, a2, b2) = uses
        if f1 == f2 or a1 == a2:
            continue
        if not is_coplanar(obj, f1, f2, cache):
            continue
        adjacency.setdefault(f1, set()).add(f2)
        adjacency.setdefault(f2, set()).add(f1)
        internal[key] = (f1, f2)

    visited = set()
    for start in adjacency:
        if start in visited:
            continue
        component = []
        stack = [start]
        visited.add(start)
        while stack:
            fi = stack.pop()
            component.append(fi)
            for nb in adjacency.get(fi, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(component) < 2:
            continue
        comp = set(component)
        internal_keys = [k for k, (f1, f2) in internal.items()
                         if f1 in comp and f2 in comp]
        # 外周の辺（向き付き）を集める
        outgoing = {}
        boundary_count = 0
        for fi in component:
            index = list(obj.face[fi].index)
            n = len(index)
            for i in range(n):
                a = index[i]
                b = index[(i + 1) % n]
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in internal and internal[key][0] in comp and internal[key][1] in comp:
                    continue
                outgoing.setdefault(a, []).append(b)
                boundary_count += 1
        # 外周が単純な輪郭でなければ（穴がある、一点で接している等）対象外
        if any(len(v) != 1 for v in outgoing.values()):
            continue
        if boundary_count != len(outgoing) or boundary_count < 3:
            continue
        loop = []
        v = next(iter(outgoing))
        for _ in range(boundary_count):
            loop.append(v)
            v = outgoing[v][0]
        if v != loop[0] or len(set(loop)) != len(loop):
            continue
        return (component, loop, len(internal_keys))
    return None


def delete_region_edges(obj, candidate):
    component, loop, count = candidate
    material = obj.face[component[0]].material
    new_fi = obj.addFace(loop)
    obj.face[new_fi].material = material
    for fi in sorted(component, reverse=True):
        obj.deleteFace(fi, 1)
    return count


def count_hole_blocked_edges(obj):
    # 同一平面の面の集まりの外周が複数の輪になる場合、その集まりの
    # 内部の辺は、削除すると穴の開いた面ができるため削除できない。
    # その辺の数を数える。
    edges = collect_edges(obj)
    cache = {}
    adjacency = {}
    internal = {}
    for key, uses in edges.items():
        if len(uses) != 2:
            continue
        (f1, a1, b1), (f2, a2, b2) = uses
        if f1 == f2 or a1 == a2:
            continue
        if not is_coplanar(obj, f1, f2, cache):
            continue
        adjacency.setdefault(f1, set()).add(f2)
        adjacency.setdefault(f2, set()).add(f1)
        internal[key] = (f1, f2)

    count = 0
    visited = set()
    for start in adjacency:
        if start in visited:
            continue
        component = []
        stack = [start]
        visited.add(start)
        while stack:
            fi = stack.pop()
            component.append(fi)
            for nb in adjacency.get(fi, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(component) < 2:
            continue
        comp = set(component)
        internal_keys = [k for k, (f1, f2) in internal.items()
                         if f1 in comp and f2 in comp]
        outgoing = {}
        boundary_count = 0
        for fi in component:
            index = list(obj.face[fi].index)
            n = len(index)
            for i in range(n):
                a = index[i]
                b = index[(i + 1) % n]
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in internal and internal[key][0] in comp and internal[key][1] in comp:
                    continue
                outgoing.setdefault(a, []).append(b)
                boundary_count += 1
        if any(len(v) != 1 for v in outgoing.values()):
            continue
        if boundary_count != len(outgoing):
            continue
        loops = 0
        seen = set()
        for v0 in outgoing:
            if v0 in seen:
                continue
            loops += 1
            v = v0
            while v not in seen:
                seen.add(v)
                v = outgoing[v][0]
        if loops > 1:
            count += len(internal_keys)
    return count


def main():
    doc = MQSystem.getDocument()
    obj = get_target_object(doc)
    if obj is None:
        return

    if obj.lock == 1:
        MQSystem.messageBox("選択オブジェクトは編集不可のため、処理を行いませんでした。")
        return

    merged = merge_duplicate_vertices(obj)

    removed_vertices = 0
    removed_edges = 0
    # 1つ消すごとに再判定し、候補がなくなったら終わる
    while True:
        vi = find_vertex_candidate(obj)
        if vi is not None:
            delete_vertex(obj, vi)
            removed_vertices += 1
            continue
        region = find_region_candidate(obj)
        if region is not None:
            removed_edges += delete_region_edges(obj, region)
            continue
        candidate = find_edge_candidate(obj)
        if candidate is not None:
            delete_edge(obj, candidate)
            removed_edges += 1
            continue
        break

    print("merged duplicate vertices:", merged)
    print("removed vertices:", removed_vertices)
    hole_blocked = count_hole_blocked_edges(obj)
    print("removed edges:", removed_edges)
    print("hole-blocked edges:", hole_blocked)
    MQSystem.messageBox(
        "重複頂点を %d 個統合し、不要な頂点を %d 個、不要な辺を %d 本削除しました。\n"
        "穴の開いた面になるため削除できなかった辺が %d 本あります。"
        % (merged, removed_vertices, removed_edges, hole_blocked)
    )


main()
