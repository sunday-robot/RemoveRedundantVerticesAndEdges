# 不要な頂点・辺を削除する
#   1. 座標が完全一致する重複頂点を統合する（最初に1回だけ）
#   2. 不要な頂点（接続辺がちょうど2本で直線上の頂点）の削除と、
#      不要な辺（ちょうど2面に共有され、2面が同一平面の辺）の削除を繰り返す
# 対象: 選択オブジェクトのみ
# UV・頂点カラー・マテリアル境界は無視する（マテリアル自体は片方の面から引き継ぐ）
# 部分的にだけ接する面（辺が1面にしか属していない場合）は対象外
#
# 速度対策: 頂点座標と面を最初に1回だけ読み込み、全ての判定・削除を
# メモリ上で行い、最後に結果の面をまとめて書き戻す。

import math
from collections import deque

# 閾値（度）。直線・同一平面とみなす角度の許容差
ANGLE_TOL_DEG = 0.1

# 外積の長さがこれ以下の頂点は、法線のサンプルから除外する
CROSS_LENGTH_MIN = 0.001

# 法線の標準偏差がこれを超える面は、平面とはみなさない
NORMAL_STD_MAX = 0.1

_COS_TOL = math.cos(math.radians(ANGLE_TOL_DEG))


def get_target_object(doc):
    idx = doc.currentObjectIndex
    if 0 <= idx < doc.numObject:
        return doc.object[idx]
    return None


def clean_index(index):
    cleaned = []
    for i in index:
        if not cleaned or cleaned[-1] != i:
            cleaned.append(i)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


class Mesh(object):
    # positions: 頂点番号 -> (x, y, z) または None
    # faces: 面ID -> 頂点番号のリスト
    # materials: 面ID -> マテリアル
    def __init__(self, positions, faces, materials):
        self.positions = positions
        self.faces = faces
        self.materials = materials
        self.next_face_id = (max(faces) + 1) if faces else 0
        self.normal_cache = {}

    def add_face(self, index, material):
        fi = self.next_face_id
        self.next_face_id += 1
        self.faces[fi] = index
        self.materials[fi] = material
        return fi

    def remove_face(self, fi):
        del self.faces[fi]
        del self.materials[fi]
        self.normal_cache.pop(fi, None)


def merge_duplicate_vertices(mesh):
    canonical = {}
    replace = {}
    for vi, p in enumerate(mesh.positions):
        if p is None:
            continue
        if p in canonical:
            replace[vi] = canonical[p]
        else:
            canonical[p] = vi
    if not replace:
        return 0
    for fi in list(mesh.faces):
        index = mesh.faces[fi]
        if not any(i in replace for i in index):
            continue
        new_index = clean_index([replace.get(i, i) for i in index])
        if len(new_index) >= 3 and len(set(new_index)) == len(new_index):
            mesh.faces[fi] = new_index
        else:
            mesh.remove_face(fi)
    return len(replace)


def is_collinear(positions, vi, a, b):
    p = positions[vi]
    pa = positions[a]
    pb = positions[b]
    if p is None or pa is None or pb is None:
        return False
    ax, ay, az = pa[0] - p[0], pa[1] - p[1], pa[2] - p[2]
    bx, by, bz = pb[0] - p[0], pb[1] - p[1], pb[2] - p[2]
    la = math.sqrt(ax * ax + ay * ay + az * az)
    lb = math.sqrt(bx * bx + by * by + bz * bz)
    if la == 0.0 or lb == 0.0:
        return False
    cosang = (ax * bx + ay * by + az * bz) / (la * lb)
    # 角度が180度+-許容差 <=> cos が -cos(許容差) 以下
    return cosang <= -_COS_TOL


def edge_key(a, b):
    return (a, b) if a < b else (b, a)


def remove_collinear_vertices(mesh):
    # 接続辺がちょうど2本で直線上の頂点を、候補キューで順に削除する。
    # 削除の影響を受ける頂点だけを再判定する。
    neighbors = {}
    vertex_faces = {}
    edge_count = {}
    for fi, index in mesh.faces.items():
        n = len(index)
        for i in range(n):
            a = index[i]
            b = index[(i + 1) % n]
            vertex_faces.setdefault(a, set()).add(fi)
            if a == b:
                continue
            key = edge_key(a, b)
            edge_count[key] = edge_count.get(key, 0) + 1
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)

    def change_edge(a, b, delta, queue):
        if a == b:
            return
        key = edge_key(a, b)
        count = edge_count.get(key, 0) + delta
        if count <= 0:
            edge_count.pop(key, None)
            if a in neighbors:
                neighbors[a].discard(b)
            if b in neighbors:
                neighbors[b].discard(a)
        else:
            edge_count[key] = count
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
        queue.append(a)
        queue.append(b)

    removed = 0
    queue = deque(v for v, nb in neighbors.items() if len(nb) == 2)
    in_queue = set(queue)
    while queue:
        vi = queue.popleft()
        in_queue.discard(vi)
        nb = neighbors.get(vi)
        if not nb or len(nb) != 2:
            continue
        a, b = tuple(nb)
        if not is_collinear(mesh.positions, vi, a, b):
            continue
        # vi を含む面から vi を取り除く
        affected = list(vertex_faces.get(vi, ()))
        if not affected:
            continue
        touched = deque()
        for fi in affected:
            index = mesh.faces.get(fi)
            if index is None or vi not in index:
                continue
            n = len(index)
            for i in range(n):
                change_edge(index[i], index[(i + 1) % n], -1, touched)
                vertex_faces[index[i]].discard(fi)
            new_index = clean_index([i for i in index if i != vi])
            if len(new_index) >= 3:
                mesh.faces[fi] = new_index
                mesh.normal_cache.pop(fi, None)
                m = len(new_index)
                for i in range(m):
                    change_edge(new_index[i], new_index[(i + 1) % m], 1, touched)
                    vertex_faces.setdefault(new_index[i], set()).add(fi)
            else:
                mesh.remove_face(fi)
        vertex_faces.pop(vi, None)
        neighbors.pop(vi, None)
        removed += 1
        for v in touched:
            if v != vi and v not in in_queue and len(neighbors.get(v, ())) == 2:
                queue.append(v)
                in_queue.add(v)
    return removed


def largest_eigenpair(matrix):
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(50):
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
            theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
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


def face_planar_normal(mesh, fi):
    cache = mesh.normal_cache
    if fi in cache:
        return cache[fi]
    index = mesh.faces[fi]
    positions = mesh.positions
    n = len(index)
    # 座標を先に並べて、同じ頂点を繰り返し引かない
    pts = [positions[i] for i in index]
    m00 = m01 = m02 = m11 = m12 = m22 = 0.0
    total_weight = 0.0
    sx = sy = sz = 0.0
    result = None
    if all(p is not None for p in pts):
        for i in range(n):
            pa = pts[i - 1]
            pb = pts[i]
            pc = pts[(i + 1) % n]
            abx, aby, abz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
            bcx, bcy, bcz = pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2]
            cx = aby * bcz - abz * bcy
            cy = abz * bcx - abx * bcz
            cz = abx * bcy - aby * bcx
            length = math.sqrt(cx * cx + cy * cy + cz * cz)
            if length <= CROSS_LENGTH_MIN:
                continue
            inv = 1.0 / length
            ux, uy, uz = cx * inv, cy * inv, cz * inv
            sx += cx
            sy += cy
            sz += cz
            # 重み length、サンプル unit の外積。length * u * u = c * u
            m00 += cx * ux
            m01 += cx * uy
            m02 += cx * uz
            m11 += cy * uy
            m12 += cy * uz
            m22 += cz * uz
            total_weight += length
    if total_weight > 0.0:
        inv_total = 1.0 / total_weight
        matrix = [[m00 * inv_total, m01 * inv_total, m02 * inv_total],
                  [m01 * inv_total, m11 * inv_total, m12 * inv_total],
                  [m02 * inv_total, m12 * inv_total, m22 * inv_total]]
        eigenvalue, normal = largest_eigenpair(matrix)
        if eigenvalue is not None:
            variance = max(0.0, 1.0 - eigenvalue)
            if math.sqrt(variance) <= NORMAL_STD_MAX:
                dot = normal[0] * sx + normal[1] * sy + normal[2] * sz
                if dot < 0.0:
                    normal = tuple(-x for x in normal)
                if dot != 0.0:
                    result = normal
    cache[fi] = result
    return result


def collect_coplanar(mesh):
    # 同一平面の2面に共有される辺について、面の隣接関係を集める
    edges = {}
    for fi, index in mesh.faces.items():
        n = len(index)
        for i in range(n):
            a = index[i]
            b = index[(i + 1) % n]
            if a == b:
                continue
            edges.setdefault(edge_key(a, b), []).append((fi, a, b))
    adjacency = {}
    internal = {}
    for key, uses in edges.items():
        if len(uses) != 2:
            continue
        (f1, a1, b1), (f2, a2, b2) = uses
        if f1 == f2 or a1 == a2:
            continue
        n1 = face_planar_normal(mesh, f1)
        if n1 is None:
            continue
        n2 = face_planar_normal(mesh, f2)
        if n2 is None:
            continue
        dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
        if dot < _COS_TOL:
            continue
        adjacency.setdefault(f1, set()).add(f2)
        adjacency.setdefault(f2, set()).add(f1)
        internal[key] = (f1, f2)
    return adjacency, internal


def components_of(adjacency):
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
        if len(component) >= 2:
            yield component


def boundary_outgoing(mesh, component, comp, internal):
    outgoing = {}
    boundary_count = 0
    for fi in component:
        index = mesh.faces[fi]
        n = len(index)
        for i in range(n):
            a = index[i]
            b = index[(i + 1) % n]
            if a == b:
                continue
            key = edge_key(a, b)
            pair = internal.get(key)
            if pair is not None and pair[0] in comp and pair[1] in comp:
                continue
            outgoing.setdefault(a, []).append(b)
            boundary_count += 1
    return outgoing, boundary_count


def merge_coplanar_regions(mesh):
    # 同一平面の面の集まりを、外周が単純な輪郭1つになるものについて
    # 全て同時に1面へ置き換える。集まり同士は重ならない。
    adjacency, internal = collect_coplanar(mesh)
    if not internal:
        return 0
    # 面 -> その面が属する集まりの内部辺数（集まりごとに数える）
    merges = []
    comp_id = {}
    components = list(components_of(adjacency))
    for ci, component in enumerate(components):
        for fi in component:
            comp_id[fi] = ci
    internal_count = [0] * len(components)
    for f1, f2 in internal.values():
        internal_count[comp_id[f1]] += 1
    for ci, component in enumerate(components):
        comp = set(component)
        outgoing, boundary_count = boundary_outgoing(
            mesh, component, comp, internal)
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
        merges.append((component, loop, internal_count[ci]))
    removed = 0
    for component, loop, count in merges:
        material = mesh.materials[component[0]]
        for fi in component:
            mesh.remove_face(fi)
        mesh.add_face(loop, material)
        removed += count
    return removed


def chain(index, start, end):
    i = index.index(start)
    result = []
    while True:
        v = index[i % len(index)]
        result.append(v)
        if v == end:
            return result
        i += 1


def merge_coplanar_pairs(mesh):
    # 集まり全体では統合できなかった場合の、2面ずつの統合。
    # 重ならない組をまとめて統合する。
    adjacency, internal = collect_coplanar(mesh)
    if not internal:
        return 0
    # 内部辺の向き付き使用箇所が必要なので辺を再収集する
    uses_of = {}
    for fi, index in mesh.faces.items():
        n = len(index)
        for i in range(n):
            a = index[i]
            b = index[(i + 1) % n]
            if a == b:
                continue
            key = edge_key(a, b)
            if key in internal:
                uses_of.setdefault(key, []).append((fi, a, b))
    used = set()
    merges = []
    for key, uses in uses_of.items():
        if len(uses) != 2:
            continue
        (f1, a1, b1), (f2, a2, b2) = uses
        if f1 in used or f2 in used:
            continue
        merged = chain(mesh.faces[f1], b1, a1) + \
            chain(mesh.faces[f2], b2, a2)[1:-1]
        merged = clean_index(merged)
        if len(merged) < 3 or len(set(merged)) != len(merged):
            continue
        used.add(f1)
        used.add(f2)
        merges.append((f1, f2, merged))
    for f1, f2, merged in merges:
        material = mesh.materials[f1]
        mesh.remove_face(f1)
        mesh.remove_face(f2)
        mesh.add_face(merged, material)
    return len(merges)


def count_hole_blocked_edges(mesh):
    adjacency, internal = collect_coplanar(mesh)
    count = 0
    comp_id = {}
    components = list(components_of(adjacency))
    for ci, component in enumerate(components):
        for fi in component:
            comp_id[fi] = ci
    internal_count = [0] * len(components)
    for f1, f2 in internal.values():
        internal_count[comp_id[f1]] += 1
    for ci, component in enumerate(components):
        comp = set(component)
        outgoing, boundary_count = boundary_outgoing(
            mesh, component, comp, internal)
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
            count += internal_count[ci]
    return count


def load_mesh(obj):
    positions = []
    for vi in range(obj.numVertex):
        vert = obj.vertex[vi]
        if vert is None:
            positions.append(None)
        else:
            p = vert.getPos()
            positions.append((p.x, p.y, p.z))
    faces = {}
    materials = {}
    for fi in range(obj.numFace):
        face = obj.face[fi]
        if face is None:
            continue
        index = list(face.index)
        # 削除済みの面は、頂点番号列が空の面として残っている
        if not index:
            continue
        faces[fi] = index
        materials[fi] = face.material
    return Mesh(positions, faces, materials)


def write_back(obj, mesh, original_face_count):
    # 結果の面を先に全て追加してから、元の面を降順に削除する。
    # 頂点番号は元のまま使う。
    for fi in sorted(mesh.faces):
        new_fi = obj.addFace(mesh.faces[fi])
        obj.face[new_fi].material = mesh.materials[fi]
    for fi in range(original_face_count - 1, -1, -1):
        face = obj.face[fi]
        if face is not None and list(face.index):
            obj.deleteFace(fi, 1)
    # 空き枠を詰めて、頂点・面のインデックスを切り詰める
    obj.compact()


def main():
    doc = MQSystem.getDocument()
    obj = get_target_object(doc)
    if obj is None:
        return

    if obj.lock == 1:
        MQSystem.messageBox("選択オブジェクトは編集不可のため、処理を行いませんでした。")
        return

    original_face_count = obj.numFace
    mesh = load_mesh(obj)

    merged = merge_duplicate_vertices(mesh)

    removed_vertices = 0
    removed_edges = 0
    while True:
        removed_vertices += remove_collinear_vertices(mesh)
        count = merge_coplanar_regions(mesh)
        if count:
            removed_edges += count
            continue
        count = merge_coplanar_pairs(mesh)
        if count:
            removed_edges += count
            continue
        break

    hole_blocked = count_hole_blocked_edges(mesh)

    if merged or removed_vertices or removed_edges:
        write_back(obj, mesh, original_face_count)

    print("merged duplicate vertices:", merged)
    print("removed vertices:", removed_vertices)
    print("removed edges:", removed_edges)
    print("hole-blocked edges:", hole_blocked)
    MQSystem.messageBox(
        "重複頂点を %d 個統合し、不要な頂点を %d 個、不要な辺を %d 本削除しました。\n"
        "穴の開いた面になるため削除できなかった辺が %d 本あります。"
        % (merged, removed_vertices, removed_edges, hole_blocked)
    )


main()
