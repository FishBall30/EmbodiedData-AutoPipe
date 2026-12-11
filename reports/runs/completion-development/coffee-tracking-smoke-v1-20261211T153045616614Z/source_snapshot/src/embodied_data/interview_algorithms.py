"""Small executable Day8-9 exercises, independent of robot model claims."""
from collections import deque
import math
import numpy as np


def rotate_square(matrix):
    """Return a clockwise 90-degree rotation; input is not mutated (LC48)."""
    n = len(matrix)
    if any(len(row) != n for row in matrix): raise ValueError("square matrix required")
    return [[matrix[n-1-row][column] for row in range(n)] for column in range(n)]


def spiral_order(matrix):
    """Four shrinking boundaries, O(rows*columns) traversal (LC54)."""
    if not matrix: return []
    if any(len(row) != len(matrix[0]) for row in matrix): raise ValueError("rectangular matrix required")
    result, top, left, bottom, right = [], 0, 0, len(matrix)-1, len(matrix[0])-1
    while top <= bottom and left <= right:
        result.extend(matrix[top][left:right+1]); top += 1
        for row in range(top, bottom+1): result.append(matrix[row][right])
        right -= 1
        if top <= bottom:
            result.extend(reversed(matrix[bottom][left:right+1])); bottom -= 1
        if left <= right:
            for row in range(bottom, top-1, -1): result.append(matrix[row][left])
            left += 1
    return result


def max_water(heights):
    """Two pointers; discarding the shorter side cannot lose a better pair (LC11)."""
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in heights): raise ValueError("nonnegative finite heights required")
    left, right, best = 0, len(heights)-1, 0
    while left < right:
        best = max(best, min(heights[left], heights[right]) * (right-left))
        if heights[left] <= heights[right]: left += 1
        else: right -= 1
    return best


def count_subarrays(values, target):
    """Prefix sum counts; update after querying to exclude empty subarrays (LC560)."""
    if type(target) is not int or any(type(v) is not int for v in values): raise ValueError("integer sequence required")
    counts, total, answer = {0: 1}, 0, 0
    for value in values:
        total += value
        answer += counts.get(total-target, 0)
        counts[total] = counts.get(total, 0) + 1
    return answer


class TwoStackQueue:
    """Each element transfers at most once, amortized O(1) operations (LC232)."""
    def __init__(self): self._incoming, self._outgoing = [], []
    def push(self, value): self._incoming.append(value)
    def _transfer(self):
        if not self._outgoing:
            while self._incoming: self._outgoing.append(self._incoming.pop())
    def peek(self):
        self._transfer()
        if not self._outgoing: raise IndexError("empty queue")
        return self._outgoing[-1]
    def pop(self):
        self.peek()
        return self._outgoing.pop()
    def empty(self): return not self._incoming and not self._outgoing


def _real(value, name):
    array = np.asarray(value)
    def has_bool(item):
        return isinstance(item,(bool,np.bool_)) or isinstance(item,(list,tuple)) and any(has_bool(x) for x in item)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all() or has_bool(value) or (array.size and np.max(np.abs(array))>1e100): raise ValueError(f"{name}: bounded finite real array required")
    return array.astype(np.float64)


def box_iou(first, second):
    """Continuous xyxy half-open box convention; empty union -> None."""
    a, b = _real(first, "box"), _real(second, "box")
    if a.shape != (4,) or b.shape != (4,) or np.any(a[2:] < a[:2]) or np.any(b[2:] < b[:2]): raise ValueError("invalid xyxy box")
    intersection = float(np.prod(np.maximum(0., np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))))
    union = float(np.prod(a[2:]-a[:2]) + np.prod(b[2:]-b[:2]) - intersection)
    return intersection / union if union > 0 else None


def nms(boxes, scores, threshold=0.5):
    """Class-agnostic greedy NMS; stable original-index tie order; strict > cutoff."""
    boxes, scores = _real(boxes, "boxes"), _real(scores, "scores")
    if boxes.size == 0 and scores.size == 0: return []
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),): raise ValueError("NMS shape mismatch")
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1 or np.any(boxes[:,2:] <= boxes[:,:2]): raise ValueError("invalid NMS boxes/threshold")
    remaining = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    selected = []
    while remaining:
        index, *remaining = remaining
        selected.append(index)
        remaining = [j for j in remaining if box_iou(boxes[index], boxes[j]) <= threshold]
    return selected


def median_filter(values, window=3):
    """Centered odd-window median, edge replication; does not imply causal filtering."""
    array = _real(values, "series")
    if array.ndim != 1 or not len(array) or type(window) is not int or window < 1 or window % 2 == 0: raise ValueError("nonempty 1D series and positive odd window required")
    padded = np.pad(array, window//2, mode="edge")
    return np.array([np.median(padded[i:i+window]) for i in range(len(array))])


def bfs_shortest_path(graph, start, goal):
    """Shortest number-of-edges path on an unweighted adjacency mapping."""
    if start not in graph or goal not in graph: raise ValueError("both endpoints must exist")
    if any(node not in graph for neighbors in graph.values() for node in neighbors): raise ValueError("dangling graph node")
    queue, parent = deque([start]), {start: None}
    while queue:
        node = queue.popleft()
        if node == goal:
            path = []
            while node is not None: path.append(node); node = parent[node]
            return path[::-1]
        for neighbor in graph[node]:
            if neighbor not in parent: parent[neighbor] = node; queue.append(neighbor)
    return None


def conv2d_numpy(inputs, weight, bias=None, *, stride=1, padding=0):
    """NCHW/OIHW dense cross-correlation (framework Conv2D convention), no groups."""
    x, w = _real(inputs, "inputs"), _real(weight, "weight")
    if x.ndim != 4 or w.ndim != 4 or x.shape[1] != w.shape[1] or min(*x.shape,*w.shape) <= 0: raise ValueError("invalid NCHW/OIHW shape")
    if type(stride) is not int or type(padding) is not int or stride < 1 or padding < 0: raise ValueError("invalid stride/padding")
    n, _, h, width = x.shape
    out, _, kh, kw = w.shape
    oh, ow = (h + 2*padding-kh)//stride+1, (width + 2*padding-kw)//stride+1
    if oh <= 0 or ow <= 0: raise ValueError("kernel larger than padded image")
    b = np.zeros(out) if bias is None else _real(bias, "bias")
    if b.shape != (out,): raise ValueError("bias shape mismatch")
    padded = np.pad(x, ((0,0),(0,0),(padding,padding),(padding,padding)))
    result = np.empty((n, out, oh, ow))
    for row in range(oh):
        for column in range(ow):
            patch = padded[:,:,row*stride:row*stride+kh,column*stride:column*stride+kw]
            result[:,:,row,column] = np.einsum("ncij,ocij->no", patch, w) + b
    if not np.isfinite(result).all(): raise ValueError("convolution output overflow")
    return result
