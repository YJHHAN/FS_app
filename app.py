import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, make_response

load_dotenv(override=True)

app = Flask(__name__)

DART_API_KEY  = os.getenv("DART_API_KEY")
DART_SUMMARY_URL = os.getenv("DART_SUMMARY_URL", "https://opendart.fss.or.kr/api/fnlttSinglAcnt.json")
DART_ALL_URL     = os.getenv("DART_ALL_URL",     "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json")
GEMINI_BASE_URL  = os.getenv("GEMINI_BASE_URL",  "https://generativelanguage.googleapis.com/v1beta/models")
GEMINI_MODEL     = os.getenv("GEMINI_MODEL",     "gemini-2.0-flash")
GROQ_API_URL     = os.getenv("GROQ_API_URL",     "https://api.groq.com/openai/v1/chat/completions")
GROQ_MODEL       = os.getenv("GROQ_MODEL",       "llama-3.3-70b-versatile")

# 분석 결과 메모리 캐시 {캐시키: 분석텍스트}
_explain_cache: dict = {}


def get_gemini_key() -> str:
    load_dotenv(override=True)
    return os.getenv("GEMINI_API_KEY", "")

def get_groq_key() -> str:
    load_dotenv(override=True)
    return os.getenv("GROQ_API_KEY", "")

# corp_code.json 메모리 로드 (빠른 검색용)
with open("corp_code.json", "r", encoding="utf-8") as f:
    CORP_LIST = json.load(f)

print(f"[OK] corp_code.json loaded: {len(CORP_LIST):,} companies")


def _search(q: str, limit: int = 20):
    """회사명 부분 일치 검색 (generator로 빠르게 stop)"""
    gen = (c for c in CORP_LIST if q in c["corp_name"])
    return list(islice(gen, limit))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/search")
def search():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify([])
    results = _search(q)
    return jsonify(results)


@app.route("/api/financial")
def financial():
    corp_code   = request.args.get("corp_code",   "").strip()
    year        = request.args.get("year",        "").strip()
    report_code = request.args.get("report_code", "11011").strip()

    if not corp_code or not year:
        return jsonify({"status": "error", "message": "corp_code와 year는 필수입니다."}), 400

    base_year = int(year)
    base_params = {"crtfc_key": DART_API_KEY, "corp_code": corp_code, "reprt_code": report_code}

    URL_SUMMARY = DART_SUMMARY_URL  # IS/BS 주요계정
    URL_ALL     = DART_ALL_URL      # 전체

    def _get(url, y, fs_div, keep_sj, src_tag):
        """DART API 호출 후 fs_div·query_year·_src 태깅. keep_sj 지정 시 해당 sj_div만 반환"""
        params = {**base_params, "bsns_year": str(y), "fs_div": fs_div}
        try:
            r = requests.get(url, params=params, timeout=15)
            r.raise_for_status()
            data = r.json()
            items = data.get("list", []) if data.get("status") == "000" else []
            if keep_sj:
                items = [i for i in items if i.get("sj_div") in keep_sj]
            for item in items:
                if not item.get("fs_div"):
                    item["fs_div"] = fs_div
                item["_src"] = src_tag
            return items
        except Exception:
            return []

    # 2개 병렬 호출 (fnlttSinglAcntAll로 IS/CIS 포함 전체 조회)
    # fnlttSinglAcnt는 fs_div 필터 없이 CFS+OFS를 혼합 반환하는 버그가 있어
    # fs_div 필드가 응답에 포함되는 fnlttSinglAcntAll만 사용함
    tasks = [
        (URL_ALL, base_year, fs, {"BS", "IS", "CIS", "CF", "SCE"}, "all")
        for fs in ["CFS", "OFS"]
    ]

    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            combined: list = []
            for items in ex.map(lambda t: _get(*t), tasks):
                combined.extend(items)

        if not combined:
            return jsonify({"status": "013", "message": "재무 데이터를 찾을 수 없습니다. 비상장사이거나 XBRL 미제출 회사는 이 API로 조회할 수 없습니다.", "list": []})

        return jsonify({"status": "000", "message": "정상",
                        "list": combined, "base_year": base_year})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/gemini-test")
def gemini_test():
    """Gemini API 키 진단 — HTML 페이지로 결과 표시"""

    gemini_key = get_gemini_key()
    key_ok = bool(gemini_key and gemini_key != "여기에_제미나이_API_키를_입력하세요")
    key_preview = (gemini_key[:8] + "…" + gemini_key[-4:]) if key_ok else "미설정"

    # 모델 테스트
    test_models = [GEMINI_MODEL, "gemini-2.0-flash-lite",
                   "gemini-1.5-flash", "gemini-1.5-flash-8b"]
    results = []
    if key_ok:
        for model in test_models:
            url = f"{GEMINI_BASE_URL}/{model}:generateContent?key={gemini_key}"
            try:
                r = requests.post(
                    url,
                    json={"contents": [{"parts": [{"text": "안녕"}]}]},
                    timeout=15,
                )
                if r.status_code == 200:
                    results.append((model, "ok", "사용 가능 — AI 분석에 이 모델을 쓸 수 있습니다"))
                elif r.status_code == 429:
                    try:
                        msg = r.json().get("error", {}).get("message", "")
                        if "limit: 0" in msg:
                            reason = "무료 할당량이 0으로 설정됨 (API 키 재발급 필요)"
                        else:
                            reason = "분당 요청 한도 초과 — 잠시 후 재시도"
                    except Exception:
                        reason = "요청 한도 초과"
                    results.append((model, "limit", reason))
                elif r.status_code == 404:
                    results.append((model, "notfound", "이 계정에서 지원하지 않는 모델"))
                else:
                    try:
                        msg = r.json().get("error", {}).get("message", r.text[:120])
                    except Exception:
                        msg = r.text[:120]
                    results.append((model, "error", msg))
            except Exception as e:
                results.append((model, "error", str(e)))

    # Groq 테스트
    groq_key = get_groq_key()
    groq_status = ""
    if groq_key:
        try:
            rg = requests.post(
                GROQ_API_URL,
                headers={"Authorization": f"Bearer {groq_key}",
                         "Content-Type": "application/json"},
                json={"model": GROQ_MODEL,
                      "messages": [{"role": "user", "content": "안녕"}],
                      "max_tokens": 10},
                timeout=15,
            )
            if rg.status_code == 200:
                groq_status = "ok"
            else:
                groq_status = f"error:{rg.status_code}"
        except Exception as e:
            groq_status = f"error:{e}"
    else:
        groq_status = "nokey"

    if groq_status == "ok":
        results.append(("groq / llama-3.3-70b", "ok", "사용 가능 — AI 분석에 이 모델을 쓸 수 있습니다"))
    elif groq_status == "nokey":
        results.append(("groq / llama-3.3-70b", "notfound", ".env에 GROQ_API_KEY 미설정"))
    else:
        results.append(("groq / llama-3.3-70b", "error", groq_status))

    any_ok = any(s == "ok" for _, s, _ in results)

    # 상태별 스타일
    style_map = {
        "ok":       ("✅", "#d1fae5", "#065f46", "#059669"),
        "limit":    ("⚠️", "#fef3c7", "#92400e", "#d97706"),
        "notfound": ("🚫", "#f1f5f9", "#475569", "#94a3b8"),
        "error":    ("❌", "#fee2e2", "#991b1b", "#dc2626"),
    }

    rows_html = ""
    for model, status, msg in results:
        icon, bg, text_color, border = style_map.get(status, style_map["error"])
        rows_html += f"""
        <div style="display:flex;align-items:flex-start;gap:14px;padding:16px 20px;
                    background:{bg};border:1.5px solid {border};border-radius:10px;margin-bottom:10px;">
          <span style="font-size:1.4rem;line-height:1">{icon}</span>
          <div>
            <div style="font-weight:700;font-size:.95rem;color:{text_color};font-family:monospace">{model}</div>
            <div style="font-size:.85rem;color:{text_color};margin-top:4px">{msg}</div>
          </div>
        </div>"""

    if any_ok:
        summary_bg, summary_icon, summary_msg = "#d1fae5", "🎉", "AI 분석 기능을 바로 사용할 수 있습니다!"
    elif not key_ok:
        summary_bg, summary_icon, summary_msg = "#fee2e2", "🔑", ".env 파일에 GEMINI_API_KEY를 입력해주세요."
    else:
        summary_bg, summary_icon, summary_msg = "#fef3c7", "⚠️", \
            "사용 가능한 모델이 없습니다. API 키를 재발급하거나 Google AI Studio에서 확인해주세요."

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8"/>
  <title>Gemini API 진단</title>
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; background:#f0f4f8; margin:0; padding:40px 24px; }}
    .card {{ max-width:640px; margin:0 auto; background:#fff; border-radius:16px;
             box-shadow:0 4px 20px rgba(0,0,0,.08); padding:32px 36px; }}
    h1 {{ font-size:1.3rem; font-weight:800; color:#1e293b; margin:0 0 6px; }}
    .subtitle {{ font-size:.85rem; color:#64748b; margin-bottom:28px; }}
    .key-box {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px;
                padding:10px 16px; font-family:monospace; font-size:.88rem;
                color:#475569; margin-bottom:24px; }}
    .summary {{ display:flex; align-items:center; gap:12px; padding:16px 20px;
                background:{summary_bg}; border-radius:10px; margin-top:24px;
                font-weight:600; font-size:.95rem; }}
    .back {{ display:inline-block; margin-top:24px; padding:10px 22px;
             background:#2563eb; color:#fff; border-radius:8px; text-decoration:none;
             font-weight:600; font-size:.9rem; }}
    .back:hover {{ background:#1d4ed8; }}
    h2 {{ font-size:1rem; font-weight:700; color:#334155; margin:0 0 14px; }}
  </style>
</head>
<body>
<div class="card">
  <h1>🤖 Gemini API 진단 결과</h1>
  <div class="subtitle">현재 API 키로 사용 가능한 모델을 확인합니다</div>

  <div class="key-box">🔑 API 키: <strong>{key_preview}</strong></div>

  <h2>모델별 상태</h2>
  {rows_html if rows_html else '<p style="color:#94a3b8">API 키가 설정되지 않아 테스트할 수 없습니다.</p>'}

  <div class="summary">
    <span style="font-size:1.5rem">{summary_icon}</span>
    <span>{summary_msg}</span>
  </div>

  <a class="back" href="/">← 재무제표 대시보드로 돌아가기</a>
</div>
</body>
</html>"""

    resp = make_response(html)
    resp.content_type = "text/html; charset=utf-8"
    return resp


@app.route("/api/debug")
def debug_data():
    """특정 회사의 원시 DART 데이터를 HTML로 보기 좋게 표시"""
    corp_code = request.args.get("corp_code", "").strip()
    year      = request.args.get("year", "2023").strip()
    fs_div    = request.args.get("fs_div", "CFS").strip()

    if not corp_code:
        return make_response(
            "<h3>사용법: /api/debug?corp_code=00126380&year=2023&fs_div=CFS</h3>"
            "<p>삼성전자: corp_code=00126380</p>", 200)

    url = DART_ALL_URL
    params = {"crtfc_key": DART_API_KEY, "corp_code": corp_code,
              "bsns_year": year, "reprt_code": "11011", "fs_div": fs_div}
    try:
        r = requests.get(url, params=params, timeout=15)
        data = r.json()
    except Exception as e:
        return make_response(f"<h3>오류: {e}</h3>", 500)

    items = data.get("list", [])
    status = data.get("status", "?")
    msg    = data.get("message", "")

    rows_html = ""
    for it in items:
        rows_html += f"""<tr>
          <td>{it.get('sj_div','')}</td>
          <td>{it.get('account_nm','')}</td>
          <td style="text-align:right">{it.get('thstrm_amount','')}</td>
          <td style="text-align:right">{it.get('thstrm_add_amount','')}</td>
          <td>{it.get('ord','')}</td>
        </tr>"""

    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>DART 원시 데이터</title>
<style>
  body{{font-family:monospace;font-size:13px;padding:20px;background:#f8fafc}}
  table{{border-collapse:collapse;width:100%}}
  th,td{{border:1px solid #cbd5e1;padding:6px 10px}}
  th{{background:#1e293b;color:#fff}}
  tr:nth-child(even){{background:#f1f5f9}}
  .badge{{display:inline-block;padding:4px 10px;border-radius:6px;font-weight:700}}
  .ok{{background:#d1fae5;color:#065f46}}.err{{background:#fee2e2;color:#991b1b}}
</style></head><body>
<h2>📊 DART 원시 데이터 디버그</h2>
<p>corp_code=<b>{corp_code}</b> | year=<b>{year}</b> | fs_div=<b>{fs_div}</b></p>
<p>상태: <span class="badge {'ok' if status=='000' else 'err'}">{status} {msg}</span>
   | 총 항목 수: <b>{len(items)}</b></p>
<table>
  <thead><tr><th>sj_div</th><th>계정명</th>
  <th>thstrm_amount</th><th>thstrm_add_amount</th><th>ord</th></tr></thead>
  <tbody>{rows_html if rows_html else '<tr><td colspan=5>데이터 없음</td></tr>'}</tbody>
</table>
<br><a href="/">← 대시보드로</a>
</body></html>"""
    resp = make_response(html)
    resp.content_type = "text/html; charset=utf-8"
    return resp


def build_gemini_prompt(data: dict) -> str:
    company = data.get("company_name", "해당 회사")
    year    = int(data.get("year", 2023))
    fs_type = data.get("fs_type", "연결")
    m       = data.get("metrics", {})

    def fmt(key):
        v = m.get(key)
        if v is None:
            return "N/A"
        try:
            return f"{int(v):,}"
        except (ValueError, TypeError):
            return str(v)

    return f"""당신은 재무 분석 전문가입니다. {company}의 재무 데이터를 분석하여 \
일반인도 쉽게 이해할 수 있도록 한국어로 설명해주세요.

## 재무 데이터 ({fs_type}재무제표, 단위: 억원)

### 손익계산서
| 항목 | {year}년 | {year-1}년 | {year-2}년 |
|------|---------|---------|---------|
| 매출액 | {fmt('sales_0')} | {fmt('sales_1')} | {fmt('sales_2')} |
| 영업이익 | {fmt('oi_0')} | {fmt('oi_1')} | {fmt('oi_2')} |
| 당기순이익 | {fmt('ni_0')} | {fmt('ni_1')} | {fmt('ni_2')} |

### 재무상태표
| 항목 | {year}년 | {year-1}년 | {year-2}년 |
|------|---------|---------|---------|
| 자산총계 | {fmt('assets_0')} | {fmt('assets_1')} | {fmt('assets_2')} |
| 부채총계 | {fmt('liab_0')} | {fmt('liab_1')} | {fmt('liab_2')} |
| 자본총계 | {fmt('equity_0')} | {fmt('equity_1')} | {fmt('equity_2')} |

### 현금흐름표
| 항목 | {year}년 | {year-1}년 | {year-2}년 |
|------|---------|---------|---------|
| 영업활동현금흐름 | {fmt('ocf_0')} | {fmt('ocf_1')} | {fmt('ocf_2')} |

## 분석 요청
위 데이터를 바탕으로 아래 항목을 마크다운 형식으로 작성해주세요. \
전문 용어는 쉬운 말로 풀어서 설명하고, 수치를 구체적으로 언급해주세요.

1. **📈 수익성 분석** — 매출과 이익의 추세 및 영업이익률·순이익률
2. **🛡️ 안전성 분석** — 부채비율과 재무구조 건전성 평가
3. **🚀 성장성 분석** — 3년간 주요 지표 변화
4. **💰 현금흐름 분석** — 영업활동 현금흐름의 의미와 수익 대비 현금 창출력
5. **📋 종합 평가** — 전반적인 재무 상태 요약 및 주의사항
"""


def _call_gemini(prompt: str, api_key: str) -> str:
    """Gemini API 호출 → 텍스트 반환 (실패 시 예외)"""
    url = f"{GEMINI_BASE_URL}/{GEMINI_MODEL}:generateContent?key={api_key}"
    r = requests.post(
        url,
        json={"contents": [{"parts": [{"text": prompt}]}],
              "generationConfig": {"temperature": 0.7, "maxOutputTokens": 2048}},
        timeout=60,
    )
    if r.status_code == 429:
        msg = ""
        try:
            msg = r.json().get("error", {}).get("message", "")
        except Exception:
            pass
        raise RuntimeError(f"GEMINI_429:{msg}")
    r.raise_for_status()
    return (
        r.json().get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
    )


def _call_groq(prompt: str, api_key: str) -> str:
    """Groq API 호출 → 텍스트 반환 (실패 시 예외)"""
    r = requests.post(
        GROQ_API_URL,
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"},
        json={"model": GROQ_MODEL,
              "messages": [{"role": "user", "content": prompt}],
              "temperature": 0.7, "max_tokens": 2048},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


@app.route("/api/explain", methods=["POST"])
def explain():
    gemini_key = get_gemini_key()
    groq_key   = get_groq_key()

    if not gemini_key and not groq_key:
        return jsonify({"error": ".env 파일에 GEMINI_API_KEY 또는 GROQ_API_KEY를 입력해주세요."}), 400

    data    = request.json or {}
    company = data.get("company_name", "")
    year    = data.get("year", "")
    fs_type = data.get("fs_type", "")

    cache_key = f"{company}|{year}|{fs_type}"
    if cache_key in _explain_cache:
        return jsonify({"text": _explain_cache[cache_key], "cached": True})

    prompt = build_gemini_prompt(data)
    text   = ""
    used   = ""

    # Gemini 우선 시도
    if gemini_key:
        try:
            text = _call_gemini(prompt, gemini_key)
            used = "Gemini"
        except RuntimeError as e:
            if not groq_key:
                detail = str(e).replace("GEMINI_429:", "")
                return jsonify({"error": f"Gemini 오류: {detail}"}), 429
        except Exception:
            pass  # Gemini 실패 → Groq으로 폴백

    # Groq 폴백
    if not text and groq_key:
        try:
            text = _call_groq(prompt, groq_key)
            used = "Groq (Llama 3.3)"
        except Exception as exc:
            return jsonify({"error": f"Groq 오류: {exc}"}), 500

    if not text:
        return jsonify({"error": "AI 응답이 비어 있습니다. 잠시 후 다시 시도해주세요."}), 500

    _explain_cache[cache_key] = text
    return jsonify({"text": text, "model": used})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
