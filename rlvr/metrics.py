"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, comb, fsum
from random import Random

from .objectives import _is_finite_number


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần các số nguyên thỏa 1 ≤ k ≤ n và 0 ≤ c ≤ n.")
    if n - c < k:
        return 1.0
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(values, dict) for values in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng.")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là số nguyên dương và seed phải là số nguyên.")
    for task_id, family in families.items():
        if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
            raise ValueError("ID và họ bài phải là chuỗi khác rỗng.")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError("Giá trị của mỗi cặp phải là số hữu hạn.")

    by_family = defaultdict(list)
    for task_id in sorted(families):
        by_family[families[task_id]].append(a[task_id] - b[task_id])
    strata = [by_family[family] for family in sorted(by_family)]

    rng = Random(seed)
    estimate = fsum(delta for group in strata for delta in group) / len(a)
    replicates = sorted(
        fsum(group[rng.randrange(len(group))] for group in strata for _ in group) / len(a)
        for _ in range(iters)
    )
    return estimate, replicates[ceil(0.025 * iters) - 1], replicates[ceil(0.975 * iters) - 1]


def _summarize_tasks(tasks: list[list[dict]], ks: tuple[int, ...]) -> dict[str, float]:
    sampled_counts = []
    greedy_correct = formatted = truncated = total_length = total_rows = 0
    for samples in tasks:
        n = c = 0
        for row in samples:
            if row["greedy"]:
                greedy_correct += row["correct"]
            else:
                n += 1
                c += row["correct"]
            formatted += row["formatted"]
            truncated += row["truncated"]
            total_length += row["length"]
        total_rows += len(samples)
        sampled_counts.append((n, c))
    result = {
        f"pass_at_{k}": fsum(pass_at_k(n, c, k) for n, c in sampled_counts) / len(tasks)
        for k in ks
    }
    result.update(
        greedy_accuracy=greedy_correct / len(tasks),
        format_rate=formatted / total_rows,
        truncation_rate=truncated / total_rows,
        mean_length=total_length / total_rows,
    )
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    if not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes, bytearray)):
        raise ValueError("k_list phải là một dãy số nguyên.")
    ks = tuple(k_list)
    if any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("Các giá trị k phải là số nguyên dương, không trùng.")

    by_checkpoint = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng completion phải là dict.")
        for field in ("checkpoint", "family", "id"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"{field} phải là chuỗi khác rỗng.")
        for field in ("sample_idx", "length"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"{field} phải là số nguyên không âm.")
        for field in ("greedy", "formatted", "truncated"):
            if type(row.get(field)) is not bool:
                raise ValueError(f"{field} phải là bool.")
        if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
            raise ValueError("correct phải là số nguyên 0 hoặc 1.")
        by_checkpoint[row["checkpoint"]][row["id"]].append(row)

    result = {}
    for checkpoint, by_id in sorted(by_checkpoint.items()):
        by_family = defaultdict(list)
        for samples in by_id.values():
            family = samples[0]["family"]
            if any(row["family"] != family for row in samples):
                raise ValueError("Mỗi ID trong một checkpoint chỉ được thuộc một họ.")
            if len({row["sample_idx"] for row in samples}) != len(samples):
                raise ValueError("sample_idx phải duy nhất trong mỗi cặp checkpoint và ID.")
            if sum(row["greedy"] for row in samples) != 1:
                raise ValueError("Mỗi cặp checkpoint và ID cần đúng một mẫu greedy.")
            n = len(samples) - 1
            if n < max(ks, default=1):
                raise ValueError("Không đủ số mẫu thường để tính pass@k.")
            by_family[family].append(samples)

        result[checkpoint] = _summarize_tasks(list(by_id.values()), ks)
        result[checkpoint]["by_family"] = {
            family: _summarize_tasks(samples, ks) for family, samples in sorted(by_family.items())
        }
    return result
