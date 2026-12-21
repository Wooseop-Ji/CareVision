"""
CareVision 낙상 데이터셋 채점 + 자동 리포트

바탕화면 '낙상' 폴더의 AI Hub 낙상 영상·라벨로
정탐/미탐/오탐 · Precision/Recall/F1 · 감지 지연을 측정하고
HTML/JSON 리포트를 생성합니다.

사용법:
  python evaluate_dataset.py --max-videos 5
  python evaluate_dataset.py --max-videos 5 --report reports/baseline.html
  python evaluate_dataset.py --video "영상.mp4" --label "라벨.json"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from dataset_config import FALLDOWN_DATA_ROOT, get_label_video_pairs, paths_status
from fall_detector import analyze_video_file


def load_aihub_label(label_path: Path) -> dict:
    """AI Hub JSON 라벨에서 낙상 구간(프레임)을 추출합니다."""
    data = json.loads(label_path.read_text(encoding="utf-8"))
    ann = data.get("annotations", {})
    fps = float(ann.get("fps") or 30.0)
    objects = ann.get("object") or []

    starts, ends = [], []
    for obj in objects:
        if "startFrame" in obj and "endFrame" in obj:
            starts.append(float(obj["startFrame"]))
            ends.append(float(obj["endFrame"]))

    if not starts:
        raise ValueError(f"낙상 구간 없음: {label_path}")

    return {
        "fps": fps,
        "gt_start": min(starts),
        "gt_end": max(ends),
        "gt_start_sec": min(starts) / fps,
        "gt_end_sec": max(ends) / fps,
        "resource": ann.get("resource", label_path.stem),
    }


def verdict(
    det_frame: int | None,
    gt_start: float,
    gt_end: float,
    fps: float,
    pre_sec: float = 0.5,
    post_sec: float = 8.0,
) -> dict:
    """첫 낙상 감지 프레임과 정답 구간을 비교합니다."""
    if det_frame is None:
        return {"result": "미탐", "detail": "낙상 미검출", "latency_s": None}

    pre = gt_start - pre_sec * fps
    post = gt_end + post_sec * fps

    if det_frame < pre:
        early = (gt_start - det_frame) / fps
        return {
            "result": "오탐",
            "detail": f"낙상 {early:.1f}s 전에 울림",
            "latency_s": None,
        }
    if det_frame > post:
        late = (det_frame - gt_end) / fps
        return {
            "result": "미탐",
            "detail": f"구간 이후 검출(+{late:.1f}s)",
            "latency_s": None,
        }

    return {
        "result": "정탐",
        "detail": "구간 내 검출",
        "latency_s": round(max(0.0, (det_frame - gt_start) / fps), 2),
    }


def evaluate_pair(
    label_path: Path,
    video_path: Path,
    args: argparse.Namespace,
) -> dict:
    """라벨·영상 한 쌍을 채점합니다 (동영상 전용 FallJudge 경로)."""
    label = load_aihub_label(label_path)
    # GT 전후만 스캔해 긴 영상 채점 가속 (기준선 보정용 여유 포함)
    warm = float(getattr(args, "warm_sec", 12.0) or 12.0)
    start_sec = max(0.0, float(label["gt_start_sec"]) - warm)
    end_sec = float(label["gt_end_sec"]) + float(args.post) + 4.0
    analysis = analyze_video_file(
        video_path,
        target_fps=args.fps,
        resize=args.resize,
        stop_on_fall=True,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    det_frame = analysis.get("fall_frame")
    v = verdict(
        det_frame,
        label["gt_start"],
        label["gt_end"],
        label["fps"],
        args.pre,
        args.post,
    )
    return {
        "video": video_path.name,
        "label": label_path.name,
        "result": v["result"],
        "detail": v["detail"],
        "latency_s": v["latency_s"],
        "gt_start_f": int(label["gt_start"]),
        "gt_end_f": int(label["gt_end"]),
        "gt_start_sec": round(label["gt_start_sec"], 2),
        "gt_end_sec": round(label["gt_end_sec"], 2),
        "det_f": det_frame,
        "det_sec": analysis.get("fall_time_sec"),
        "duration_sec": analysis.get("duration_sec"),
        "frames_analyzed": analysis.get("frames_analyzed"),
        "last_status": analysis.get("last_status"),
    }


def summarize(rows: list[dict]) -> dict:
    """정탐/미탐/오탐 + Precision/Recall/F1 집계."""
    tp = sum(r["result"] == "정탐" for r in rows)
    fn = sum(r["result"] == "미탐" for r in rows)
    fp = sum(r["result"] == "오탐" for r in rows)
    lats = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    n = len(rows)
    precision = (100.0 * tp / (tp + fp)) if (tp + fp) else 0.0
    recall = (100.0 * tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall)
        else 0.0
    )
    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "precision_pct": round(precision, 1),
        "recall_pct": round(recall, 1),
        "f1_pct": round(f1, 1),
        "avg_latency_s": round(sum(lats) / len(lats), 2) if lats else None,
        "median_latency_s": (
            round(sorted(lats)[len(lats) // 2], 2) if lats else None
        ),
    }


def save_test_set(pairs: list[tuple[Path, Path]], out_path: Path) -> None:
    """재현용 고정 테스트 세트 목록 저장."""
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(pairs),
        "videos": [
            {"label": str(lp), "video": str(vp), "name": vp.name}
            for lp, vp in pairs
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_json_report(
    summary: dict,
    rows: list[dict],
    meta: dict,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "meta": meta,
        "summary": summary,
        "rows": rows,
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_html_report(
    summary: dict,
    rows: list[dict],
    meta: dict,
    out_path: Path,
) -> None:
    """브라우저에서 여는 성능 리포트 HTML."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def esc(s: object) -> str:
        return (
            str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    result_class = {"정탐": "ok", "미탐": "fn", "오탐": "fp"}
    row_html = []
    for r in rows:
        cls = result_class.get(r["result"], "")
        lat = "-" if r.get("latency_s") is None else f"{r['latency_s']:.2f}"
        det = "-" if r.get("det_sec") is None else f"{r['det_sec']:.1f}"
        row_html.append(
            f"<tr class='{cls}'>"
            f"<td>{esc(r['video'])}</td>"
            f"<td>{esc(r['result'])}</td>"
            f"<td>{esc(r['detail'])}</td>"
            f"<td>{r['gt_start_sec']:.1f} ~ {r['gt_end_sec']:.1f}</td>"
            f"<td>{det}</td>"
            f"<td>{lat}</td>"
            f"</tr>"
        )

    avg_lat = (
        f"{summary['avg_latency_s']:.2f}s"
        if summary.get("avg_latency_s") is not None
        else "-"
    )
    med_lat = (
        f"{summary['median_latency_s']:.2f}s"
        if summary.get("median_latency_s") is not None
        else "-"
    )

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CareVision 성능 리포트</title>
  <style>
    :root {{
      --bg: #f6f7f4; --ink: #1a1c1a; --muted: #5c635c;
      --line: #d5d9d2; --ok: #1f6b4a; --fn: #9b1c1c; --fp: #8a5a10;
    }}
    body {{
      margin: 0; font-family: "Malgun Gothic", "Noto Sans KR", sans-serif;
      background: var(--bg); color: var(--ink); line-height: 1.5;
    }}
    .page {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }}
    h1 {{ margin: 0 0 6px; color: var(--ok); font-size: 1.6rem; }}
    .sub {{ color: var(--muted); margin: 0 0 20px; }}
    .stats {{
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;
      margin: 18px 0 28px;
    }}
    .stat {{
      background: #fff; border: 1px solid var(--line); border-radius: 10px;
      padding: 14px;
    }}
    .stat strong {{ display: block; font-size: 1.35rem; }}
    .stat span {{ color: var(--muted); font-size: 0.85rem; }}
    table {{
      width: 100%; border-collapse: collapse; background: #fff;
      border: 1px solid var(--line); border-radius: 10px; overflow: hidden;
      font-size: 0.9rem;
    }}
    th, td {{ padding: 10px 11px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ background: #eef2ee; }}
    tr.ok td:nth-child(2) {{ color: var(--ok); font-weight: 700; }}
    tr.fn td:nth-child(2) {{ color: var(--fn); font-weight: 700; }}
    tr.fp td:nth-child(2) {{ color: var(--fp); font-weight: 700; }}
    .meta {{
      background: #fff; border: 1px solid var(--line); border-radius: 10px;
      padding: 12px 14px; margin-bottom: 20px; font-size: 0.88rem; color: var(--muted);
    }}
    .note {{
      margin-top: 20px; padding: 12px 14px; background: #fff8e8;
      border-left: 4px solid var(--fp); border-radius: 0 8px 8px 0; font-size: 0.9rem;
    }}
    @media (max-width: 720px) {{
      .stats {{ grid-template-columns: 1fr 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <h1>CareVision 성능 리포트</h1>
    <p class="sub">AI Hub 낙상 영상 기준 자동 채점 · {esc(meta.get("generated_at", ""))}</p>

    <div class="meta">
      분석 FPS: {esc(meta.get("fps"))} ·
      리사이즈: {esc(meta.get("resize"))} ·
      허용창: 낙상 전 {esc(meta.get("pre"))}s / 후 {esc(meta.get("post"))}s ·
      영상 수: {summary["n"]} ·
      경로: {esc(meta.get("engine", "analyze_video_file"))}
    </div>

    <div class="stats">
      <div class="stat"><strong>{summary["precision_pct"]}%</strong><span>Precision</span></div>
      <div class="stat"><strong>{summary["recall_pct"]}%</strong><span>Recall</span></div>
      <div class="stat"><strong>{summary["f1_pct"]}%</strong><span>F1</span></div>
      <div class="stat"><strong>{avg_lat}</strong><span>평균 감지 지연 (중앙값 {med_lat})</span></div>
    </div>

    <div class="stats">
      <div class="stat"><strong>{summary["tp"]}</strong><span>정탐 (TP)</span></div>
      <div class="stat"><strong>{summary["fn"]}</strong><span>미탐 (FN)</span></div>
      <div class="stat"><strong>{summary["fp"]}</strong><span>오탐 (FP)</span></div>
      <div class="stat"><strong>{summary["n"]}</strong><span>평가 영상</span></div>
    </div>

    <h2>영상별 결과</h2>
    <table>
      <thead>
        <tr>
          <th>영상</th>
          <th>결과</th>
          <th>상세</th>
          <th>정답 구간(초)</th>
          <th>검출(초)</th>
          <th>지연(초)</th>
        </tr>
      </thead>
      <tbody>
        {"".join(row_html)}
      </tbody>
    </table>

    <div class="note">
      <strong>해석</strong><br />
      · Precision = TP / (TP+FP) — 울린 경보 중 맞은 비율<br />
      · Recall = TP / (TP+FN) — 실제 낙상 중 잡은 비율<br />
      · 지연 = (검출 프레임 − 정답 시작) / fps (정탐만)<br />
      · 전체 재실행: <code>python evaluate_dataset.py --max-videos N --report reports/baseline.html</code>
    </div>
  </div>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CareVision 낙상 데이터셋 채점")
    parser.add_argument("--video", type=Path, help="단일 영상 경로")
    parser.add_argument("--label", type=Path, help="단일 라벨 JSON 경로")
    parser.add_argument("--max-videos", type=int, default=0, help="최대 채점 개수 (0=전체)")
    parser.add_argument("--fps", type=float, default=12.0, help="분석 FPS (기본 12, 동영상 경로와 동일)")
    parser.add_argument("--resize", type=int, default=960, help="긴 변 리사이즈 (0=원본)")
    parser.add_argument("--pre", type=float, default=2.0, help="낙상 전 오탐 허용(초, 라벨 경계 여유)")
    parser.add_argument("--post", type=float, default=8.0, help="낙상 후 미탐 허용(초)")
    parser.add_argument(
        "--warm-sec",
        type=float,
        default=12.0,
        help="GT 시작 전 분석 시작 여유(초). 서있음 기준선 보정용",
    )
    parser.add_argument("--out", type=Path, help="결과 CSV 경로")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports") / "latest.html",
        help="HTML 리포트 경로 (기본 reports/latest.html)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("reports") / "latest.json",
        help="JSON 리포트 경로",
    )
    parser.add_argument(
        "--save-test-set",
        type=Path,
        default=Path("reports") / "test_set.json",
        help="이번 평가에 쓴 영상 목록 저장",
    )
    args = parser.parse_args()

    status = paths_status()
    print("[경로]", json.dumps(status, ensure_ascii=False, indent=2))

    if args.video and args.label:
        pairs = [(args.label, args.video)]
    else:
        if FALLDOWN_DATA_ROOT is None:
            print("바탕화면 '낙상' 폴더를 찾지 못했습니다.")
            print("환경변수 CAREVISION_NAKSSANG_ROOT 로 경로를 지정할 수 있습니다.")
            sys.exit(1)
        pairs = get_label_video_pairs()
        if args.max_videos > 0:
            pairs = pairs[: args.max_videos]

    if not pairs:
        print("채점할 라벨·영상 쌍이 없습니다.")
        sys.exit(1)

    save_test_set(pairs, args.save_test_set)
    print(f"\n고정 테스트 세트 저장: {args.save_test_set}")
    print(f"채점 시작: {len(pairs)}개 영상 (analyze_video_file, stop_on_fall)\n")

    rows: list[dict] = []
    for i, (label_path, video_path) in enumerate(pairs, 1):
        print(f"[{i}/{len(pairs)}] {video_path.name} ... ", end="", flush=True)
        try:
            row = evaluate_pair(label_path, video_path, args)
            rows.append(row)
            lat = (
                f", latency={row['latency_s']:.2f}s"
                if row.get("latency_s") is not None
                else ""
            )
            print(f"{row['result']} — {row['detail']}{lat}")
        except Exception as exc:
            print(f"오류: {exc}")

    if not rows:
        print("성공한 채점 결과가 없습니다.")
        sys.exit(1)

    summary = summarize(rows)
    print("\n=== 집계 ===")
    print(f"  영상 수: {summary['n']}")
    print(f"  정탐(TP): {summary['tp']}")
    print(f"  미탐(FN): {summary['fn']}")
    print(f"  오탐(FP): {summary['fp']}")
    print(f"  Precision: {summary['precision_pct']}%")
    print(f"  Recall: {summary['recall_pct']}%")
    print(f"  F1: {summary['f1_pct']}%")
    if summary["avg_latency_s"] is not None:
        print(f"  평균 감지 지연: {summary['avg_latency_s']}s")
        print(f"  중앙값 지연: {summary['median_latency_s']}s")

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "fps": args.fps,
        "resize": args.resize,
        "pre": args.pre,
        "post": args.post,
        "engine": "analyze_video_file (video CFG, stop_on_fall)",
        "paths": status,
    }

    write_html_report(summary, rows, meta, args.report)
    write_json_report(summary, rows, meta, args.json_out)
    print(f"\nHTML 리포트: {args.report.resolve()}")
    print(f"JSON 리포트: {args.json_out.resolve()}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV: {args.out}")


if __name__ == "__main__":
    main()
