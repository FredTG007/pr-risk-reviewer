"""Render the single-file, zero-dependency HTML Review Workbench.

The page embeds all data as JSON (safely escaped) plus hand-written CSS / vanilla
JS: no CDN, no fonts, no network — it works from ``file://`` with zero console
errors. Supports Dark/Light themes via a toggle, ``?theme=light|dark`` and the
OS preference.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from . import __version__


def _slim_hillclimb(hc: dict[str, Any] | None) -> dict[str, Any] | None:
    if not hc:
        return None
    keep_metrics = ("precision", "recall", "f1", "fpr", "accuracy", "hunk_f1", "catch_rate", "review_load", "tp", "fp", "fn", "tn", "cases")

    def m(d: dict[str, Any]) -> dict[str, Any]:
        return {k: d.get(k) for k in keep_metrics if k in d}

    return {
        "suite": hc.get("suite"),
        "config": hc.get("config"),
        "split": hc.get("split"),
        "baseline": {k: m(v) for k, v in hc["baseline"].items()},
        "tuned": {k: (m(v) if isinstance(v, dict) else v) for k, v in hc["tuned"].items()},
        "lift": hc.get("lift"),
        "cv": hc.get("cv"),
        "trajectory": [
            {"s": t["step"], "r": t["restart"], "i": t["iteration"], "tr": t["train"], "va": t["val"], "o": t["objective"], "c": t.get("current_objective")}
            for t in hc.get("trajectory", [])
        ],
        "weight_deltas": hc.get("weight_deltas", [])[:12],
        "predictions": hc.get("predictions"),
        "elapsed_sec": hc.get("elapsed_sec"),
    }


def _slim_suite(suite: dict[str, Any] | None) -> dict[str, Any] | None:
    if not suite:
        return None
    return {
        "stats": suite.get("stats"),
        "repos": suite.get("repos"),
        "cases": [
            {"id": c["id"], "kind": c["kind"], "label": c["label"], "subject": c["subject"][:110], "lines": c["lines_added"] + c["lines_removed"],
             "hunks": len(c["hunks"]), "bug_hunks": sum(1 for h in c["hunks"] if h.get("bug_hunk")), "fixed_by": c.get("fixed_by", [])}
            for c in suite.get("cases", [])
        ],
    }


def _json_for_script(data: Any) -> str:
    s = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return s.replace("</", "<\\/").replace("<!--", "<\\u0021--").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def render_dashboard(review: dict[str, Any], hillclimb: dict[str, Any] | None = None, suite: dict[str, Any] | None = None,
                     title: str | None = None) -> str:
    src = review.get("source", {})
    title = title or f"PR Risk Workbench · {src.get('repo') or 'diff'} · {src.get('spec', '')}"
    payload = {"review": review, "hc": _slim_hillclimb(hillclimb), "suite": _slim_suite(suite), "version": __version__}
    return (
        TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__VERSION__", html.escape(__version__))
        .replace("__DATA__", _json_for_script(payload))
    )


def write_dashboard(path: str | Path, review: dict[str, Any], hillclimb: dict[str, Any] | None = None,
                    suite: dict[str, Any] | None = None, title: str | None = None) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_dashboard(review, hillclimb, suite, title), encoding="utf-8")
    return out


TEMPLATE = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="pr-risk-reviewer __VERSION__">
<title>__TITLE__</title>
<link rel="icon" href="data:,">
<script>
(function(){try{var q=new URLSearchParams(location.search).get('theme');var t=q||localStorage.getItem('prr-theme')||(matchMedia('(prefers-color-scheme: light)').matches?'light':'dark');if(t!=='light'&&t!=='dark')t='dark';document.documentElement.setAttribute('data-theme',t);}catch(e){}})();
</script>
<style>
:root{
  --font: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  --r: 10px;
  --good:#0aac23; --warn:#fbb315; --serious:#f18a59; --crit:#dc3c3d;
}
:root[data-theme="dark"]{
  color-scheme: dark;
  --bg:#0f1012; --surface:#17181b; --surface-2:#1d1f23; --surface-3:#25272c; --line:#2c2f35; --line-2:#3a3d44;
  --text:#eceef1; --text-2:#a3a7af; --text-3:#757a83;
  --accent:#338ced; --accent-soft:rgba(51,140,237,.16);
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --s4:#d28e05; --s5:#e24d8b; --s6:#0aac23; --s7:#9887ef; --s8:#eb6263; --s9:#8a8f98;
  --add-bg:rgba(10,172,35,.13); --add-fg:#7fdc8f; --del-bg:rgba(235,98,99,.14); --del-fg:#f39a9a; --ctx-fg:#9aa0a9;
  --tok-kw:#9887ef; --tok-str:#e0b25a; --tok-com:#6c727c; --tok-num:#5fb6e8;
  --heat-0:#1e2a3a; --shadow: 0 1px 0 rgba(255,255,255,.03) inset, 0 8px 24px rgba(0,0,0,.25);
  --crit-text:#ff8a8a; --warn-text:#ffd166; --good-text:#62d777;
}
:root[data-theme="light"]{
  color-scheme: light;
  --bg:#f4f5f7; --surface:#ffffff; --surface-2:#f8f9fa; --surface-3:#eef0f3; --line:#e3e6ea; --line-2:#d3d7dd;
  --text:#16181c; --text-2:#555b65; --text-3:#80868f;
  --accent:#1b64be; --accent-soft:rgba(37,125,224,.10);
  --s1:#257de0; --s2:#f47230; --s3:#00b894; --s4:#f2a600; --s5:#ee7fac; --s6:#008a17; --s7:#6a4ce2; --s8:#ec4647; --s9:#8a8f98;
  --add-bg:#e6f6e9; --add-fg:#0b6b1d; --del-bg:#fdeaea; --del-fg:#a82525; --ctx-fg:#5c636d;
  --tok-kw:#5a3fd0; --tok-str:#9a5b00; --tok-com:#8a9099; --tok-num:#1b64be;
  --heat-0:#e8eef6; --shadow: 0 1px 2px rgba(16,24,40,.05), 0 6px 18px rgba(16,24,40,.06);
  --crit-text:#b42324; --warn-text:#8a5a00; --good-text:#0b6b1d;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);font-family:var(--font);font-size:13px;line-height:1.45;-webkit-font-smoothing:antialiased}
body{transition:background .2s ease,color .2s ease}
button,input,select{font:inherit;color:inherit}
.num{font-variant-numeric:tabular-nums}
.wrap{max-width:1480px;margin:0 auto;padding:0 24px 40px}
/* header */
.top{position:sticky;top:0;z-index:20;background:color-mix(in srgb,var(--bg) 86%,transparent);backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
.top .wrap{display:flex;align-items:center;gap:16px;height:58px;padding-bottom:0}
.brand{display:flex;align-items:center;gap:10px;font-weight:650;letter-spacing:-.01em;font-size:14px;white-space:nowrap}
.mark{width:26px;height:26px;border-radius:7px;background:linear-gradient(135deg,var(--s1),var(--s7));display:grid;place-items:center;color:#fff;font-size:12px;font-weight:800}
.crumbs{display:flex;gap:8px;align-items:center;color:var(--text-2);min-width:0;overflow:hidden;white-space:nowrap}
.crumbs code{font-family:var(--mono);font-size:12px;background:var(--surface-3);border:1px solid var(--line);padding:2px 7px;border-radius:6px;color:var(--text)}
.sp{flex:1}
.btn{display:inline-flex;align-items:center;gap:7px;height:32px;padding:0 12px;border-radius:8px;border:1px solid var(--line-2);background:var(--surface);cursor:pointer;font-weight:550;font-size:12.5px}
.btn:hover{border-color:var(--accent)}
.btn:focus-visible,.chip:focus-visible,.seg button:focus-visible,.qrow:focus-visible,.hk:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.kbd{font-family:var(--mono);font-size:10.5px;border:1px solid var(--line-2);border-bottom-width:2px;border-radius:4px;padding:0 4px;color:var(--text-2)}
/* sections */
.eyebrow{font-size:10.5px;font-weight:650;letter-spacing:.09em;text-transform:uppercase;color:var(--text-3)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);box-shadow:var(--shadow)}
.card-h{display:flex;align-items:center;gap:10px;padding:14px 16px 10px}
.card-h h2{margin:0;font-size:13.5px;font-weight:650;letter-spacing:-.005em}
.card-h .sub{color:var(--text-3);font-size:12px}
.grid-kpi{display:grid;grid-template-columns:1.05fr 1.35fr 1fr 1.15fr;gap:14px;margin:18px 0 14px}
.kpi{padding:14px 16px;min-height:150px;display:flex;flex-direction:column;gap:8px}
.kpi .big{font-size:30px;font-weight:680;letter-spacing:-.02em;line-height:1}
.kpi .unit{font-size:13px;color:var(--text-3);font-weight:500}
.kpi .foot{color:var(--text-2);font-size:12px;margin-top:auto}
.gauge-row{display:flex;align-items:center;gap:14px}
.lvl{display:inline-flex;align-items:center;gap:6px;font-weight:650;font-size:11.5px;letter-spacing:.04em;padding:3px 8px;border-radius:999px;border:1px solid currentColor}
.lvl.CRITICAL,.lvl.HIGH{color:var(--crit-text)} .lvl.MODERATE{color:var(--warn-text)} .lvl.LOW{color:var(--good-text)}
.stack{display:flex;height:10px;border-radius:5px;overflow:hidden;gap:2px;background:var(--surface)}
.stack i{display:block;height:100%;border-radius:3px}
.tri{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.tri div{display:flex;flex-direction:column;gap:2px}
.tri b{font-size:17px;font-weight:650}
.tri span{font-size:11.5px;color:var(--text-2)}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;flex:none}
.clmini{display:flex;flex-direction:column;gap:4px;margin-top:2px}
.clmini .r{display:grid;grid-template-columns:142px 1fr 26px;white-space:nowrap;align-items:center;gap:8px;font-size:11.5px;color:var(--text-2)}
.clmini .bar{height:6px;border-radius:3px;background:var(--surface-3);overflow:hidden}
.clmini .bar i{display:block;height:100%;border-radius:3px}
.lift{display:flex;align-items:baseline;gap:10px}
.lift .arrow{color:var(--text-3);font-size:18px}
.delta{font-weight:650;font-size:12px;padding:2px 7px;border-radius:999px}
.delta.up{color:var(--good-text);background:color-mix(in srgb,var(--good) 14%,transparent)}
.delta.down{color:var(--crit-text);background:color-mix(in srgb,var(--crit) 14%,transparent)}
.delta.flat{color:var(--text-2);background:var(--surface-3)}
.mini-metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;font-size:11.5px;color:var(--text-2)}
.mini-metrics b{display:block;color:var(--text);font-size:13px}
/* main grid */
.grid-main{display:grid;grid-template-columns:minmax(0,1.62fr) minmax(0,1fr);gap:14px;align-items:start}
.col{display:flex;flex-direction:column;gap:14px;min-width:0}
.filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:0 16px 12px;border-bottom:1px solid var(--line)}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{display:inline-flex;align-items:center;gap:6px;height:26px;padding:0 9px;border-radius:999px;border:1px solid var(--line-2);background:var(--surface);cursor:pointer;font-size:12px;color:var(--text-2)}
.chip[aria-pressed="true"]{background:var(--accent-soft);border-color:var(--accent);color:var(--text)}
.chip .n{color:var(--text-3);font-size:11px}
.seg{display:inline-flex;border:1px solid var(--line-2);border-radius:8px;overflow:hidden}
.seg button{border:0;background:transparent;height:28px;padding:0 10px;font-size:12px;cursor:pointer;color:var(--text-2);border-right:1px solid var(--line)}
.seg button:last-child{border-right:0}
.seg button[aria-pressed="true"]{background:var(--surface-3);color:var(--text);font-weight:600}
.search{position:relative;flex:1;min-width:180px}
.search input{width:100%;height:30px;border-radius:8px;border:1px solid var(--line-2);background:var(--surface-2);padding:0 34px 0 30px;outline:none}
.search input:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
.search svg{position:absolute;left:9px;top:8px;color:var(--text-3)}
.search .kbd{position:absolute;right:8px;top:7px}
.fchip{display:none;align-items:center;gap:6px;height:26px;padding:0 6px 0 10px;border-radius:999px;background:var(--accent-soft);border:1px solid var(--accent);font-size:12px;font-family:var(--mono)}
.fchip.on{display:inline-flex}
.fchip button{border:0;background:transparent;cursor:pointer;color:var(--text-2);font-size:14px;line-height:1}
.hlist{max-height:880px;overflow:auto;padding:8px}
.empty{padding:40px;text-align:center;color:var(--text-3)}
.hk{border:1px solid var(--line);border-radius:9px;background:var(--surface-2);margin-bottom:8px;overflow:hidden}
.hk.reviewed{opacity:.6}
.hk-h{display:grid;grid-template-columns:auto 44px minmax(0,1fr) auto;gap:10px;align-items:center;padding:9px 12px;cursor:pointer}
.hk-h:hover{background:var(--surface-3)}
.tier{display:inline-flex;align-items:center;gap:5px;font-size:10.5px;font-weight:700;letter-spacing:.04em;padding:2px 7px;border-radius:5px;white-space:nowrap}
.tier.MUST_REVIEW{color:var(--crit-text);background:color-mix(in srgb,var(--crit) 15%,transparent)}
.tier.SPOT_CHECK{color:var(--warn-text);background:color-mix(in srgb,var(--warn) 17%,transparent)}
.tier.AUTO_SAFE{color:var(--good-text);background:color-mix(in srgb,var(--good) 14%,transparent)}
.score{font-family:var(--mono);font-weight:700;font-size:13px;text-align:right}
.fpath{font-family:var(--mono);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.fpath .ln{color:var(--text-3)}
.meta{display:flex;gap:6px;align-items:center;flex-wrap:wrap;justify-content:flex-end}
.dchip{display:inline-flex;align-items:center;gap:5px;font-size:11px;color:var(--text-2);white-space:nowrap}
.sig{font-size:10.5px;padding:1px 6px;border-radius:4px;border:1px solid var(--line-2);color:var(--text-2);white-space:nowrap;font-family:var(--mono)}
.sig b{color:var(--text)}
.hk-b{display:none;border-top:1px solid var(--line)}
.hk.open .hk-b{display:block}
.why{padding:10px 14px;display:grid;grid-template-columns:minmax(0,1fr) 220px;gap:14px;background:var(--surface)}
.why ul{margin:0;padding-left:16px;color:var(--text-2)}
.why li{margin:2px 0}
.why li:first-child{color:var(--text);font-weight:600}
.sigbars{display:flex;flex-direction:column;gap:3px}
.sigbars .r{display:grid;grid-template-columns:86px 1fr 30px;gap:6px;align-items:center;font-size:10.5px;color:var(--text-2)}
.sigbars .t{height:5px;background:var(--surface-3);border-radius:3px;overflow:hidden}
.sigbars .t i{display:block;height:100%;background:var(--accent);border-radius:3px}
.diff{font-family:var(--mono);font-size:11.8px;line-height:1.55;overflow:auto;max-height:460px;background:var(--surface-2)}
.diff table{border-collapse:collapse;width:100%}
.diff td{padding:0 10px;white-space:pre;vertical-align:top}
.diff td.no{color:var(--text-3);text-align:right;user-select:none;width:1%;padding:0 6px;font-size:11px}
.diff tr.a{background:var(--add-bg)} .diff tr.a td.c{color:var(--add-fg)}
.diff tr.d{background:var(--del-bg)} .diff tr.d td.c{color:var(--del-fg)}
.diff tr.x td.c{color:var(--ctx-fg)}
.diff .hh{color:var(--accent);background:var(--accent-soft)}
.t-kw{color:var(--tok-kw)} .t-str{color:var(--tok-str)} .t-com{color:var(--tok-com);font-style:italic} .t-num{color:var(--tok-num)}
tr.a .t-kw,tr.d .t-kw{font-weight:600}
.more{padding:6px 12px;color:var(--text-3);font-size:11.5px}
/* heatmap */
.heat{position:relative;height:330px;margin:0 16px 10px;border-radius:8px;overflow:hidden}
.heat svg{display:block;width:100%;height:100%}
.heat rect.f{cursor:pointer;stroke:var(--surface);stroke-width:2}
.heat rect.f:hover,.heat rect.f.sel{stroke:var(--text);stroke-width:2}
.heat text{pointer-events:none;font-family:var(--mono);font-size:10.5px}
.legend{display:flex;align-items:center;gap:10px;padding:0 16px 14px;color:var(--text-3);font-size:11px}
.ramp{flex:1;height:8px;border-radius:4px;max-width:220px}
/* queue */
.qhead{display:flex;align-items:center;gap:10px;padding:0 16px 10px}
.prog{flex:1;height:6px;border-radius:3px;background:var(--surface-3);overflow:hidden}
.prog i{display:block;height:100%;background:var(--good);border-radius:3px;transition:width .25s ease}
.qlist{max-height:506px;overflow:auto;border-top:1px solid var(--line)}
.qrow{display:grid;grid-template-columns:22px 34px minmax(0,1fr) auto;gap:8px;align-items:center;padding:7px 16px;border-bottom:1px solid var(--line);cursor:pointer}
.qrow:hover,.qrow.focus{background:var(--surface-3)}
.qrow input{width:15px;height:15px;accent-color:var(--good);cursor:pointer;margin:0}
.qrow.done .fpath{text-decoration:line-through;color:var(--text-3)}
.qrow .score{font-size:12px}
.hint{padding:9px 16px;color:var(--text-3);font-size:11.5px;display:flex;gap:10px;flex-wrap:wrap}
/* eval row */
.grid-eval{display:grid;grid-template-columns:minmax(0,1.62fr) minmax(0,1fr);gap:14px;margin-top:14px}
.chart{position:relative;padding:0 8px 6px}
.chart svg{display:block;width:100%}
.chart .axis text{fill:var(--text-3);font-size:10.5px;font-family:var(--font)}
.chart .grid line{stroke:var(--line);stroke-width:1}
.tip{position:fixed;pointer-events:none;z-index:50;background:var(--surface);border:1px solid var(--line-2);border-radius:8px;box-shadow:var(--shadow);padding:8px 10px;font-size:11.5px;min-width:150px;display:none}
.tip .tt{font-weight:650;margin-bottom:4px;font-family:var(--mono);font-size:11px;word-break:break-all}
.tip .tr{display:flex;justify-content:space-between;gap:12px;color:var(--text-2)}
.tip .tr b{color:var(--text);font-variant-numeric:tabular-nums}
.lg{display:flex;gap:14px;flex-wrap:wrap;padding:0 16px 10px;font-size:11.5px;color:var(--text-2)}
.lg span{display:inline-flex;align-items:center;gap:6px}
.lg i{display:inline-block;width:16px;height:0;border-top:2px solid}
.wd{padding:0 16px 14px;display:flex;flex-direction:column;gap:5px}
.wd .r{display:grid;grid-template-columns:150px 1fr 104px;gap:8px;align-items:center;font-size:11.5px}
.wd .r code{font-family:var(--mono);font-size:11px;color:var(--text-2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.wd .track{position:relative;height:12px}
.wd .track::before{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;border-left:1px solid var(--line-2)}
.wd .track i{position:absolute;top:2px;height:8px;border-radius:2px}
.wd .v{font-family:var(--mono);font-size:10.5px;color:var(--text-3);text-align:right}
.mtable{width:100%;border-collapse:collapse;font-size:12px}
.mtable th,.mtable td{padding:6px 10px;text-align:right;border-bottom:1px solid var(--line)}
.mtable th:first-child,.mtable td:first-child{text-align:left}
.mtable th{font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;color:var(--text-3);font-weight:650}
.mtable tr.tuned td{font-weight:650}
.cases{max-height:262px;overflow:auto;border-top:1px solid var(--line)}
.case{display:grid;grid-template-columns:62px minmax(0,1fr) 48px 48px;gap:8px;align-items:center;padding:5px 16px;border-bottom:1px solid var(--line);font-size:11.5px}
.case .k{font-size:10px;font-weight:700;letter-spacing:.04em;color:var(--text-2)}
.case .s{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--text-2)}
.case .s code{font-family:var(--mono);color:var(--text);margin-right:6px}
.yes{color:var(--good-text);font-weight:650} .no{color:var(--text-3)} .bad{color:var(--crit-text);font-weight:650}
footer{color:var(--text-3);font-size:11.5px;padding:18px 0 0;display:flex;gap:16px;flex-wrap:wrap}
@media (max-width:1100px){.grid-kpi{grid-template-columns:1fr 1fr}.grid-main,.grid-eval{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<header class="top"><div class="wrap">
  <div class="brand"><div class="mark">PR</div>PR Risk Workbench</div>
  <div class="crumbs" id="crumbs"></div>
  <div class="sp"></div>
  <button class="btn" id="themeBtn" type="button" aria-label="Toggle dark / light theme" title="Toggle theme (t)">
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
    <span id="themeLbl">Light</span>
  </button>
</div></header>

<main class="wrap">
  <section class="grid-kpi" aria-label="Executive summary">
    <div class="card kpi" id="kpiScore"></div>
    <div class="card kpi" id="kpiTriage"></div>
    <div class="card kpi" id="kpiClusters"></div>
    <div class="card kpi" id="kpiLift"></div>
  </section>

  <section class="grid-main">
    <div class="col">
      <div class="card" id="clusterPanel">
        <div class="card-h"><h2>Semantic diff clusters</h2><span class="sub" id="hcount"></span><span class="sp"></span>
          <button class="btn" id="expandAll" type="button">Expand top 3</button></div>
        <div class="filters">
          <div class="chips" id="clusterChips" role="group" aria-label="Filter by cluster"></div>
          <div class="seg" id="tierSeg" role="group" aria-label="Filter by risk tier"></div>
          <span class="fchip" id="fileChip"><span id="fileChipTxt"></span><button type="button" id="fileChipX" aria-label="Clear file filter">×</button></span>
          <label class="search"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
            <input id="search" type="search" placeholder="Search files, code, signals…" aria-label="Search hunks"><span class="kbd">/</span></label>
        </div>
        <div class="hlist" id="hlist"></div>
      </div>
    </div>
    <div class="col">
      <div class="card">
        <div class="card-h"><h2>Blast-radius heatmap</h2><span class="sub">modules → files · area = changed lines · colour = risk</span></div>
        <div class="heat" id="heat"></div>
        <div class="legend"><span>risk 0</span><div class="ramp" id="ramp"></div><span>100</span><span class="sp"></span><span>▲ = churn hotspot · click to filter</span></div>
      </div>
      <div class="card">
        <div class="card-h"><h2>Human-review triage queue</h2><span class="sub" id="qsub"></span></div>
        <div class="qhead"><div class="prog"><i id="progBar" style="width:0%"></i></div><span class="num" id="progTxt"></span></div>
        <div class="qlist" id="qlist" role="list"></div>
        <div class="hint"><span><span class="kbd">j</span>/<span class="kbd">k</span> move</span><span><span class="kbd">x</span> mark reviewed</span><span><span class="kbd">↵</span> open hunk</span><span><span class="kbd">/</span> search</span><span><span class="kbd">t</span> theme</span></div>
      </div>
    </div>
  </section>

  <section class="grid-eval" id="evalRow">
    <div class="card">
      <div class="card-h"><h2>Eval hill-climb convergence</h2><span class="sub" id="convSub"></span></div>
      <div class="lg" id="convLegend"></div>
      <div class="chart" id="conv"></div>
      <div class="card-h" style="padding-top:4px"><h2 style="font-size:12.5px">Top weight deltas</h2><span class="sub">baseline → tuned, normalised by parameter range</span></div>
      <div class="wd" id="wd"></div>
    </div>
    <div class="card">
      <div class="card-h"><h2>Regression benchmark</h2><span class="sub" id="suiteSub"></span></div>
      <div style="padding:0 16px 12px"><table class="mtable" id="mtable"></table></div>
      <div class="card-h" style="padding-top:2px"><h2 style="font-size:12.5px">Historical bugs vs tuned rules</h2><span class="sub">flagged = PR gate reached</span></div>
      <div class="cases" id="cases"></div>
    </div>
  </section>
  <footer id="foot"></footer>
</main>
<div class="tip" id="tip" role="tooltip"></div>

<script id="prr-data" type="application/json">__DATA__</script>
<script>
(function(){
'use strict';
var DATA = JSON.parse(document.getElementById('prr-data').textContent);
var R = DATA.review, HC = DATA.hc, SUITE = DATA.suite;
var S = R.summary;
var DOMAINS = ['auth_security','schema_migrations','sql_data','state_concurrency','api_contracts','infra_ci','ui_frontend','tests_docs','mechanical_refactor'];
var DLABEL = {auth_security:'Auth & security',schema_migrations:'Schema migrations',sql_data:'SQL & data',state_concurrency:'State & concurrency',api_contracts:'API contracts',infra_ci:'Infra & CI',ui_frontend:'UI frontend',tests_docs:'Tests & docs',mechanical_refactor:'Mechanical'};
var DCOLOR = {auth_security:'--s8',schema_migrations:'--s7',sql_data:'--s4',state_concurrency:'--s2',api_contracts:'--s1',infra_ci:'--s5',ui_frontend:'--s3',tests_docs:'--s6',mechanical_refactor:'--s9'};
var TLABEL = {MUST_REVIEW:'MUST REVIEW',SPOT_CHECK:'SPOT CHECK',AUTO_SAFE:'AUTO-SAFE'};
var TICON = {MUST_REVIEW:'●',SPOT_CHECK:'◐',AUTO_SAFE:'○'};
var SIGLABEL = {criticality:'criticality',centrality:'centrality',hotspot:'hotspot',complexity:'complexity',error_handling:'errors',coupling:'coupling',test_gap:'test gap',size:'size'};
var byId = {}; R.hunks.forEach(function(h){ byId[h.id] = h; });

function $(id){ return document.getElementById(id); }
function el(tag, attrs, kids){
  var n = document.createElement(tag);
  if (attrs) for (var k in attrs){ if (attrs[k] == null) continue;
    if (k === 'class') n.className = attrs[k]; else if (k === 'text') n.textContent = attrs[k];
    else if (k === 'style') n.setAttribute('style', attrs[k]); else if (k.slice(0,2) === 'on') n.addEventListener(k.slice(2), attrs[k]);
    else n.setAttribute(k, attrs[k]); }
  (kids || []).forEach(function(c){ if (c == null) return; n.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); });
  return n;
}
var SVGNS = 'http://www.w3.org/2000/svg';
function sv(tag, attrs, kids){ var n = document.createElementNS(SVGNS, tag); for (var k in attrs||{}) n.setAttribute(k, attrs[k]); (kids||[]).forEach(function(c){ n.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); }); return n; }
function css(v){ return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
function fmt(x, d){ return (x == null || isNaN(x)) ? '–' : Number(x).toFixed(d == null ? 2 : d); }
function pct(x){ return (x == null) ? '–' : (100*x).toFixed(1) + '%'; }
function store(k, v){ try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch(e){ return null; } }
function tierColor(score){ return score >= R.rules.must_review ? css('--crit') : score >= R.rules.spot_check ? css('--warn') : css('--good'); }

/* ---------------- theme ---------------- */
function applyTheme(t){ document.documentElement.setAttribute('data-theme', t); $('themeLbl').textContent = t === 'dark' ? 'Light' : 'Dark'; store('prr-theme', t); renderThemed(); }
$('themeBtn').addEventListener('click', function(){ applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark'); });
$('themeLbl').textContent = document.documentElement.getAttribute('data-theme') === 'dark' ? 'Light' : 'Dark';

/* ---------------- header ---------------- */
(function(){
  var src = R.source || {}, c = $('crumbs');
  if (src.repo) c.appendChild(el('span', {text: src.repo}));
  if (src.spec) { c.appendChild(el('span', {text:'·'})); c.appendChild(el('code', {text: src.spec})); }
  if (src.commit_count) { c.appendChild(el('span', {text:'·'})); c.appendChild(el('span', {text: src.commit_count + ' commit' + (src.commit_count === 1 ? '' : 's')})); }
  c.appendChild(el('span', {text:'·'})); c.appendChild(el('span', {text: 'rules: ' + R.rules.name}));
})();

/* ---------------- KPI cards ---------------- */
function gaugeSvg(score){
  var w = 132, h = 78, cx = 66, cy = 70, r = 56, sw = 11;
  function pt(a){ return [cx + r*Math.cos(a), cy - r*Math.sin(a)]; }
  function arc(a0, a1){ var p0 = pt(a0), p1 = pt(a1); return 'M'+p0[0].toFixed(2)+' '+p0[1].toFixed(2)+' A'+r+' '+r+' 0 0 1 '+p1[0].toFixed(2)+' '+p1[1].toFixed(2); }
  var g = sv('svg', {width:w, height:h, viewBox:'0 0 '+w+' '+h, role:'img', 'aria-label':'Overall risk '+score.toFixed(0)+' of 100'});
  g.appendChild(sv('path', {d: arc(Math.PI, 0.0001), fill:'none', stroke: css('--surface-3'), 'stroke-width': sw, 'stroke-linecap':'round'}));
  var a = Math.PI * (1 - Math.max(0.01, Math.min(1, score/100)));
  g.appendChild(sv('path', {d: arc(Math.PI, a + 0.0001), fill:'none', stroke: tierColor(score >= R.rules.pr_gate ? R.rules.must_review : score), 'stroke-width': sw, 'stroke-linecap':'round'}));
  [R.rules.spot_check, R.rules.pr_gate].forEach(function(t){ var aa = Math.PI*(1 - t/100), p0 = [cx+(r-9)*Math.cos(aa), cy-(r-9)*Math.sin(aa)], p1 = [cx+(r+9)*Math.cos(aa), cy-(r+9)*Math.sin(aa)];
    g.appendChild(sv('line', {x1:p0[0], y1:p0[1], x2:p1[0], y2:p1[1], stroke: css('--text-3'), 'stroke-width':1.5})); });
  return g;
}
function renderKpis(){
  var k1 = $('kpiScore'); k1.textContent = '';
  k1.appendChild(el('div', {class:'eyebrow', text:'Overall blast-radius risk'}));
  var row = el('div', {class:'gauge-row'}, [gaugeSvg(S.overall_score), el('div', null, [
    el('div', {class:'big num'}, [String(Math.round(S.overall_score)), el('span', {class:'unit', text:' / 100'})]),
    el('div', {style:'margin-top:8px'}, [el('span', {class:'lvl ' + S.risk_level, text:(S.risk_level === 'LOW' ? '○ ' : '▲ ') + S.risk_level})])
  ])]);
  k1.appendChild(row);
  k1.appendChild(el('div', {class:'foot num', text: S.files + ' files · ' + S.hunks + ' hunks · +' + S.lines_added + ' / −' + S.lines_removed + (S.gated ? ' · senior review gate' : '')}));

  var k2 = $('kpiTriage'); k2.textContent = '';
  var T = S.triage, tot = Math.max(1, T.MUST_REVIEW.lines + T.SPOT_CHECK.lines + T.AUTO_SAFE.lines);
  k2.appendChild(el('div', {class:'eyebrow', text:'Triage breakdown · changed lines'}));
  k2.appendChild(el('div', {class:'lift'}, [el('div', {class:'big num', text: S.lines_saved.toLocaleString()}), el('span', {class:'unit', text:'lines auto-safe · ' + S.review_reduction_pct + '% less to review'})]));
  var st = el('div', {class:'stack', role:'img', 'aria-label':'Triage share of lines'});
  [['MUST_REVIEW','--crit'],['SPOT_CHECK','--warn'],['AUTO_SAFE','--good']].forEach(function(p){ var w = 100*T[p[0]].lines/tot; if (w > 0) st.appendChild(el('i', {style:'width:'+w.toFixed(2)+'%;background:var('+p[1]+')', title: TLABEL[p[0]] + ': ' + T[p[0]].lines + ' lines'})); });
  k2.appendChild(st);
  var tri = el('div', {class:'tri'});
  [['MUST_REVIEW','--crit'],['SPOT_CHECK','--warn'],['AUTO_SAFE','--good']].forEach(function(p){
    tri.appendChild(el('div', null, [el('span', null, [el('i', {class:'dot', style:'background:var('+p[1]+');margin-right:5px'}), TICON[p[0]] + ' ' + TLABEL[p[0]]]),
      el('b', {class:'num', text: T[p[0]].hunks + ' hunks'}), el('span', {class:'num', text: T[p[0]].lines.toLocaleString() + ' lines'})]));
  });
  k2.appendChild(tri);

  var k3 = $('kpiClusters'); k3.textContent = '';
  k3.appendChild(el('div', {class:'eyebrow', text:'Semantic clusters'}));
  k3.appendChild(el('div', {class:'lift'}, [el('div', {class:'big num', text: String(S.cluster_count)}), el('span', {class:'unit', text:'of 9 domains · ' + S.modules + ' modules'})]));
  var mini = el('div', {class:'clmini'}), cl = S.clusters, maxL = 1;
  Object.keys(cl).forEach(function(d){ maxL = Math.max(maxL, cl[d].lines); });
  Object.keys(cl).sort(function(a,b){ return cl[b].max_score - cl[a].max_score; }).slice(0,4).forEach(function(d){
    mini.appendChild(el('div', {class:'r'}, [el('span', null, [el('i', {class:'dot', style:'background:var('+DCOLOR[d]+');margin-right:6px'}), DLABEL[d]]),
      el('div', {class:'bar'}, [el('i', {style:'width:'+(100*cl[d].lines/maxL).toFixed(1)+'%;background:var('+DCOLOR[d]+')'})]), el('span', {class:'num', text: String(cl[d].hunks)})]));
  });
  k3.appendChild(mini);

  var k4 = $('kpiLift'); k4.textContent = '';
  k4.appendChild(el('div', {class:'eyebrow', text:'Hill-climber F1 lift · held-out'}));
  if (!HC){ k4.appendChild(el('div', {class:'foot', text:'No hill-climb report attached. Run `pr-risk-reviewer hillclimb`.'})); return; }
  var b = HC.baseline.val.f1, t = HC.tuned.val.f1, d = t - b;
  k4.appendChild(el('div', {class:'lift'}, [el('span', {class:'big num', style:'color:var(--text-3);font-size:22px', text: fmt(b)}), el('span', {class:'arrow', text:'→'}),
    el('span', {class:'big num', text: fmt(t)}), el('span', {class:'delta ' + (d > 0.0005 ? 'up' : d < -0.0005 ? 'down' : 'flat'), text: (d >= 0 ? '+' : '') + fmt(d)})]));
  var cvb = HC.cv ? HC.cv.baseline.f1 : null, cvt = HC.cv ? HC.cv.tuned.f1 : null;
  k4.appendChild(el('div', {class:'mini-metrics'}, [
    el('div', null, [el('b', {class:'num', text: fmt(cvb) + ' → ' + fmt(cvt)}), (HC.cv ? HC.cv.folds : '–') + '-fold CV F1']),
    el('div', null, [el('b', {class:'num', text: fmt(HC.baseline.all.hunk_f1) + ' → ' + fmt(HC.tuned.all.hunk_f1)}), 'hunk-level F1']),
    el('div', null, [el('b', {class:'num', text: fmt(HC.baseline.all.precision) + ' → ' + fmt(HC.tuned.all.precision)}), 'precision (all)'])
  ]));
  k4.appendChild(el('div', {class:'foot num', text: HC.suite.cases + ' mined cases (' + HC.suite.positives + ' bugs / ' + HC.suite.negatives + ' clean) · val split ' + HC.split.val}));
}

/* ---------------- cluster panel ---------------- */
var state = {cluster:'all', tier:'all', q:'', file:null, open:{}};
var reviewedKey = 'prr-reviewed-' + (R.source && R.source.head ? R.source.head : 'patch');
var reviewed = {}; try { reviewed = JSON.parse(store(reviewedKey) || '{}') || {}; } catch(e){ reviewed = {}; }
function saveReviewed(){ store(reviewedKey, JSON.stringify(reviewed)); }

function buildChips(){
  var box = $('clusterChips'); box.textContent = '';
  var counts = {}; R.hunks.forEach(function(h){ counts[h.domain] = (counts[h.domain]||0) + 1; });
  function chip(key, label, n, color){
    var b = el('button', {class:'chip', type:'button', 'aria-pressed': String(state.cluster === key), 'data-cluster': key, onclick: function(){ state.cluster = key; buildChips(); renderList(); }},
      [color ? el('i', {class:'dot', style:'background:var('+color+')'}) : null, label, el('span', {class:'n', text: String(n)})]);
    box.appendChild(b);
  }
  chip('all', 'All', R.hunks.length, null);
  DOMAINS.forEach(function(d){ if (counts[d]) chip(d, DLABEL[d], counts[d], DCOLOR[d]); });
  var seg = $('tierSeg'); seg.textContent = '';
  [['all','All tiers'],['MUST_REVIEW','Must'],['SPOT_CHECK','Spot'],['AUTO_SAFE','Safe']].forEach(function(p){
    seg.appendChild(el('button', {type:'button', 'aria-pressed': String(state.tier === p[0]), 'data-tier': p[0], onclick: function(){ state.tier = p[0]; buildChips(); renderList(); }}, [p[1]]));
  });
}
function matches(h){
  if (state.cluster !== 'all' && h.domain !== state.cluster) return false;
  if (state.tier !== 'all' && h.tier !== state.tier) return false;
  if (state.file && h.file !== state.file) return false;
  if (state.q){
    var q = state.q.toLowerCase();
    if ((h.file + ' ' + h.domain + ' ' + h.rationale.join(' ')).toLowerCase().indexOf(q) < 0){
      var hit = false; for (var i = 0; i < h.lines.length && !hit; i++) if (h.lines[i][0] !== ' ' && h.lines[i][1].toLowerCase().indexOf(q) >= 0) hit = true;
      if (!hit) return false;
    }
  }
  return true;
}
var KW = /(\/\/.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)|\b(const|let|var|function|return|if|else|elif|for|while|import|from|export|default|class|def|async|await|try|catch|except|finally|throw|raise|new|type|interface|extends|implements|public|private|readonly|null|undefined|true|false|None|True|False|self|this|switch|case|break|continue|in|of|as|with|yield|lambda|pass|SELECT|FROM|WHERE|JOIN|GROUP|ORDER|BY|INSERT|UPDATE|DELETE|CREATE|ALTER|TABLE)\b|(\b\d+(?:\.\d+)?\b)/g;
var HASHC = /\.(py|sh|bash|ya?ml|toml|rb|ini|cfg)$|(^|\/)(Dockerfile|Makefile)$/;
function highlight(td, text, file){
  var hashIdx = -1;
  if (HASHC.test(file)) { var m = /(^|\s)#/.exec(text); if (m) hashIdx = m.index + m[1].length; }
  var body = hashIdx >= 0 ? text.slice(0, hashIdx) : text, last = 0, mm;
  KW.lastIndex = 0;
  while ((mm = KW.exec(body)) !== null){
    if (mm.index > last) td.appendChild(document.createTextNode(body.slice(last, mm.index)));
    var cls = mm[1] ? 't-com' : mm[2] ? 't-str' : mm[3] ? 't-kw' : 't-num';
    td.appendChild(el('span', {class: cls, text: mm[0]}));
    last = mm.index + mm[0].length;
    if (mm[0].length === 0) KW.lastIndex++;
  }
  if (last < body.length) td.appendChild(document.createTextNode(body.slice(last)));
  if (hashIdx >= 0) td.appendChild(el('span', {class:'t-com', text: text.slice(hashIdx)}));
}
function diffView(h){
  var wrap = el('div', {class:'diff'}), tb = el('tbody');
  tb.appendChild(el('tr', null, [el('td', {class:'no'}), el('td', {class:'no'}), el('td', {class:'c hh', text: h.header})]));
  h.lines.forEach(function(L){
    var cls = L[0] === '+' ? 'a' : L[0] === '-' ? 'd' : 'x';
    var td = el('td', {class:'c'});
    td.appendChild(document.createTextNode(L[0] === ' ' ? ' ' : L[0]));
    highlight(td, L[1], h.file);
    tb.appendChild(el('tr', {class: cls}, [el('td', {class:'no', text: L[2] == null ? '' : String(L[2])}), el('td', {class:'no', text: L[3] == null ? '' : String(L[3])}), td]));
  });
  wrap.appendChild(el('table', null, [tb]));
  var out = el('div', null, [wrap]);
  if (h.truncated) out.appendChild(el('div', {class:'more', text: '… ' + h.truncated + ' more lines not embedded'}));
  return out;
}
function sigBars(h){
  var box = el('div', {class:'sigbars'}, [el('div', {class:'eyebrow', style:'margin-bottom:3px', text:'Signal contributions (pts)'})]);
  var c = h.contributions, mx = 0; Object.keys(c).forEach(function(k){ mx = Math.max(mx, c[k]); });
  Object.keys(c).sort(function(a,b){ return c[b]-c[a]; }).forEach(function(k){
    box.appendChild(el('div', {class:'r'}, [el('span', {text: SIGLABEL[k]}), el('div', {class:'t'}, [el('i', {style:'width:'+(mx ? 100*c[k]/mx : 0).toFixed(1)+'%'})]), el('span', {class:'num', style:'text-align:right', text: c[k].toFixed(1)})]));
  });
  return box;
}
function hunkCard(h){
  var card = el('article', {class:'hk' + (state.open[h.id] ? ' open' : '') + (reviewed[h.id] ? ' reviewed' : ''), id:'hk-' + h.id, 'data-id': h.id, 'data-domain': h.domain, 'data-tier': h.tier});
  var top = Object.keys(h.contributions).filter(function(k){ return k !== 'criticality'; }).sort(function(a,b){ return h.contributions[b]-h.contributions[a]; }).slice(0,3);
  var meta = el('div', {class:'meta'}, [el('span', {class:'dchip'}, [el('i', {class:'dot', style:'background:var('+DCOLOR[h.domain]+')'}), DLABEL[h.domain]])]);
  top.forEach(function(k){ if (h.contributions[k] >= 1) meta.appendChild(el('span', {class:'sig', title: 'contribution in points'}, [SIGLABEL[k] + ' ', el('b', {text: '+' + h.contributions[k].toFixed(0)})])); });
  var head = el('div', {class:'hk-h', tabindex:'0', role:'button', 'aria-expanded': String(!!state.open[h.id]), onclick: function(){ toggleCard(h.id); },
    onkeydown: function(e){ if (e.key === 'Enter' || e.key === ' '){ e.preventDefault(); toggleCard(h.id); } }}, [
    el('span', {class:'tier ' + h.tier, text: TICON[h.tier] + ' ' + TLABEL[h.tier]}),
    el('span', {class:'score num', style:'color:' + (h.tier === 'MUST_REVIEW' ? 'var(--crit-text)' : h.tier === 'SPOT_CHECK' ? 'var(--warn-text)' : 'var(--good-text)'), text: h.score.toFixed(0)}),
    el('span', {class:'fpath', title: h.file}, [h.file, el('span', {class:'ln', text: ':' + h.new_start + '  +' + h.added + ' −' + h.removed})]),
    meta]);
  card.appendChild(head);
  var body = el('div', {class:'hk-b'});
  card.appendChild(body);
  if (state.open[h.id]) fillBody(body, h);
  return card;
}
function fillBody(body, h){
  if (body.childNodes.length) return;
  var ul = el('ul'); h.rationale.forEach(function(r){ ul.appendChild(el('li', {text: r})); });
  if (h.mechanical_reason && h.mechanical < 0.5) ul.appendChild(el('li', {text: 'Partial mechanical evidence: ' + h.mechanical_reason}));
  var ev = h.evidence.filter(function(e){ return e.indexOf('kw:') === 0; }).map(function(e){ return e.slice(3); });
  if (ev.length) ul.appendChild(el('li', {text: 'Domain evidence: ' + ev.join(', ')}));
  body.appendChild(el('div', {class:'why'}, [el('div', null, [el('div', {class:'eyebrow', style:'margin-bottom:4px', text:'Why this tier'}), ul]), sigBars(h)]));
  body.appendChild(diffView(h));
}
function toggleCard(id, force){
  var open = force == null ? !state.open[id] : force;
  state.open[id] = open;
  var card = $('hk-' + id); if (!card) return;
  card.classList.toggle('open', open);
  card.querySelector('.hk-h').setAttribute('aria-expanded', String(open));
  if (open) fillBody(card.querySelector('.hk-b'), byId[id]);
}
function renderList(){
  var list = $('hlist'); list.textContent = '';
  var hs = R.hunks.filter(matches).sort(function(a,b){ return b.score - a.score; });
  $('hcount').textContent = hs.length + ' of ' + R.hunks.length + ' hunks';
  if (!hs.length){ list.appendChild(el('div', {class:'empty', text:'No hunks match these filters.'})); return; }
  var frag = document.createDocumentFragment();
  hs.slice(0, 400).forEach(function(h){ frag.appendChild(hunkCard(h)); });
  list.appendChild(frag);
  var fc = $('fileChip'); fc.classList.toggle('on', !!state.file); $('fileChipTxt').textContent = state.file ? state.file.split('/').slice(-2).join('/') : '';
}
$('search').addEventListener('input', function(e){ state.q = e.target.value.trim(); renderList(); });
$('fileChipX').addEventListener('click', function(){ state.file = null; renderList(); renderHeat(); });
$('expandAll').addEventListener('click', function(){ R.hunks.filter(matches).sort(function(a,b){ return b.score-a.score; }).slice(0,3).forEach(function(h){ toggleCard(h.id, true); }); });

/* ---------------- heatmap (squarified treemap) ---------------- */
function squarify(items, x, y, w, h){
  var out = [], rest = items.slice().filter(function(i){ return i.v > 0; }).sort(function(a,b){ return b.v - a.v; });
  var total = rest.reduce(function(s,i){ return s + i.v; }, 0); if (!total || !(w > 1) || !(h > 1)) return out;
  var scale = (w*h)/total;
  rest.forEach(function(i){ i.a = i.v*scale; });
  function worst(row, side){ var s = 0, mx = 0, mn = Infinity; row.forEach(function(r){ s += r.a; mx = Math.max(mx, r.a); mn = Math.min(mn, r.a); }); return Math.max(side*side*mx/(s*s), (s*s)/(side*side*mn)); }
  var row = [];
  while (rest.length){
    var side = Math.max(1e-6, Math.min(w, h)), c = rest[0];
    if (!row.length || worst(row.concat([c]), side) <= worst(row, side)){ row.push(c); rest.shift(); continue; }
    lay(); row = [];
  }
  if (row.length) lay();
  function lay(){
    var s = row.reduce(function(a,r){ return a + r.a; }, 0);
    if (w >= h){ var cw = h > 0 ? Math.min(w, s/h) : 0, yy = y; row.forEach(function(r){ var rh = cw > 0 ? r.a/cw : 0; out.push({item:r, x:x, y:yy, w:cw, h:rh}); yy += rh; }); x += cw; w -= cw; }
    else { var ch = w > 0 ? Math.min(h, s/w) : 0, xx = x; row.forEach(function(r){ var rw = ch > 0 ? r.a/ch : 0; out.push({item:r, x:xx, y:y, w:rw, h:ch}); xx += rw; }); y += ch; h -= ch; }
  }
  return out;
}
function heatColor(score){
  // single-hue sequential ramp (light->dark steps) over the risk score, theme-selected end-points
  var dark = document.documentElement.getAttribute('data-theme') === 'dark';
  var stops = dark ? [[30,42,58],[120,72,64],[196,72,60],[235,98,99]] : [[232,238,246],[246,196,170],[236,120,90],[200,44,46]];
  var t = Math.max(0, Math.min(1, score/100)) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(t)), f = t - i;
  var c = stops[i].map(function(v, k){ return Math.round(v + (stops[i+1][k] - v)*f); });
  return 'rgb(' + c.join(',') + ')';
}
function textOn(score){ var dark = document.documentElement.getAttribute('data-theme') === 'dark'; return (!dark && score < 45) ? '#16181c' : '#ffffff'; }
var tip = $('tip');
function showTip(e, title, rows){
  tip.textContent = ''; tip.appendChild(el('div', {class:'tt', text: title}));
  rows.forEach(function(r){ tip.appendChild(el('div', {class:'tr'}, [el('span', {text: r[0]}), el('b', {text: r[1]})])); });
  tip.style.display = 'block';
  var x = e.clientX + 14, y = e.clientY + 14, bw = tip.offsetWidth, bh = tip.offsetHeight;
  if (x + bw > innerWidth - 8) x = e.clientX - bw - 14; if (y + bh > innerHeight - 8) y = e.clientY - bh - 14;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
}
function hideTip(){ tip.style.display = 'none'; }
function renderHeat(){
  var box = $('heat'); box.textContent = '';
  var W = box.clientWidth || 520, H = box.clientHeight || 330;
  var svg = sv('svg', {viewBox:'0 0 ' + W + ' ' + H, role:'img', 'aria-label':'Treemap of changed files by risk'});
  var files = R.files.filter(function(f){ return f.hunks.length; });
  var mods = {}; files.forEach(function(f){ (mods[f.module] = mods[f.module] || {name:f.module, files:[], v:0}).files.push(f); mods[f.module].v += Math.max(4, f.added + f.removed); });
  var mrects = squarify(Object.keys(mods).map(function(k){ return mods[k]; }), 0, 0, W, H);
  mrects.forEach(function(m){
    var g = sv('g'); svg.appendChild(g);
    var hdr = m.h > 44 && m.w > 60 ? 16 : 0;
    g.appendChild(sv('rect', {x:m.x, y:m.y, width:Math.max(0,m.w), height:Math.max(0,m.h), fill: css('--surface-3'), stroke: css('--surface'), 'stroke-width':2}));
    if (hdr) g.appendChild(sv('text', {x:m.x + 6, y:m.y + 12, fill: css('--text-2'), 'font-weight':'600'}, [m.item.name.length * 6.2 > m.w - 10 ? m.item.name.slice(0, Math.max(3, Math.floor((m.w-16)/6.2))) + '…' : m.item.name]));
    var frects = squarify(m.item.files.map(function(f){ return {f:f, v:Math.max(4, f.added + f.removed)}; }), m.x + 2, m.y + hdr + 2, Math.max(0, m.w - 4), Math.max(0, m.h - hdr - 4));
    frects.forEach(function(r){
      if (!isFinite(r.x + r.y + r.w + r.h)) return;
      var f = r.item.f;
      var rect = sv('rect', {class:'f' + (state.file === f.path ? ' sel' : ''), x:r.x, y:r.y, width:Math.max(0, r.w), height:Math.max(0, r.h), rx:3, fill: heatColor(f.score), 'data-path': f.path, tabindex:'0'});
      rect.addEventListener('mousemove', function(e){ showTip(e, f.path, [['risk score', f.score.toFixed(1)], ['tier', TLABEL[f.max_tier]], ['cluster', DLABEL[f.domain]], ['changed lines', '+' + f.added + ' −' + f.removed], ['hotspot', f.hotspot.toFixed(2) + ' (' + f.prior_fixes + ' prior fixes)'], ['fan-in / dependents', f.fan_in + ' / ' + f.dependents]]); });
      rect.addEventListener('mouseleave', hideTip);
      function pick(){ state.file = state.file === f.path ? null : f.path; state.cluster = 'all'; buildChips(); renderList(); renderHeat(); }
      rect.addEventListener('click', pick);
      rect.addEventListener('keydown', function(e){ if (e.key === 'Enter') pick(); });
      svg.appendChild(rect);
      var name = f.path.split('/').pop();
      if (r.w > 46 && r.h > 20){
        var maxc = Math.floor((r.w - 10)/6.3), label = name.length > maxc ? name.slice(0, Math.max(2, maxc - 1)) + '…' : name;
        svg.appendChild(sv('text', {x:r.x + 5, y:r.y + 14, fill: textOn(f.score)}, [label]));
        if (r.h > 34) svg.appendChild(sv('text', {x:r.x + 5, y:r.y + 27, fill: textOn(f.score), opacity:'.8'}, [f.score.toFixed(0) + (f.hotspot >= 0.35 ? ' ▲' : '')]));
      }
    });
  });
  box.appendChild(svg);
  var ramp = $('ramp'), parts = []; for (var i = 0; i <= 10; i++) parts.push(heatColor(i*10) + ' ' + (i*10) + '%');
  ramp.style.background = 'linear-gradient(90deg,' + parts.join(',') + ')';
}

/* ---------------- triage queue ---------------- */
var qFocus = 0;
function renderQueue(){
  var list = $('qlist'); list.textContent = '';
  var ids = R.queue, done = ids.filter(function(id){ return reviewed[id]; }).length;
  $('qsub').textContent = ids.length + ' hunks need human eyes · ' + S.triage.AUTO_SAFE.hunks + ' auto-safe';
  $('progBar').style.width = (ids.length ? 100*done/ids.length : 100).toFixed(1) + '%';
  $('progTxt').textContent = done + ' / ' + ids.length;
  ids.forEach(function(id, idx){
    var h = byId[id];
    var cb = el('input', {type:'checkbox', 'aria-label':'Mark ' + h.file + ':' + h.new_start + ' reviewed', 'data-id': id});
    cb.checked = !!reviewed[id];
    cb.addEventListener('click', function(e){ e.stopPropagation(); });
    cb.addEventListener('change', function(){ setReviewed(id, cb.checked); });
    var row = el('div', {class:'qrow' + (reviewed[id] ? ' done' : '') + (idx === qFocus ? ' focus' : ''), role:'listitem', tabindex:'-1', 'data-id': id, onclick: function(){ qFocus = idx; openHunk(id); markFocus(); }}, [
      cb, el('span', {class:'score num', style:'color:' + (h.tier === 'MUST_REVIEW' ? 'var(--crit-text)' : 'var(--warn-text)'), text: h.score.toFixed(0)}),
      el('span', {class:'fpath', title: h.file}, [h.file.split('/').slice(-2).join('/'), el('span', {class:'ln', text: ':' + h.new_start})]),
      el('span', {class:'tier ' + h.tier, text: TICON[h.tier] + ' ' + (h.tier === 'MUST_REVIEW' ? 'MUST' : 'SPOT')})]);
    list.appendChild(row);
  });
}
function setReviewed(id, v){
  if (v) reviewed[id] = Date.now(); else delete reviewed[id];
  saveReviewed();
  var card = $('hk-' + id); if (card) card.classList.toggle('reviewed', !!v);
  renderQueue();
}
function markFocus(){ var rows = $('qlist').children; for (var i = 0; i < rows.length; i++) rows[i].classList.toggle('focus', i === qFocus); var r = rows[qFocus]; if (r && r.scrollIntoView) r.scrollIntoView({block:'nearest'}); }
function openHunk(id){
  var h = byId[id];
  if (!matches(h)){ state.cluster = 'all'; state.tier = 'all'; state.q = ''; state.file = null; $('search').value = ''; buildChips(); renderList(); renderHeat(); }
  toggleCard(id, true);
  var card = $('hk-' + id), list = $('hlist');
  if (card && list) list.scrollTop = card.offsetTop - list.offsetTop - 8;
}
document.addEventListener('keydown', function(e){
  var tag = (e.target && e.target.tagName) || '';
  if (tag === 'INPUT' || tag === 'TEXTAREA'){ if (e.key === 'Escape') e.target.blur(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  var n = R.queue.length;
  if (e.key === '/'){ e.preventDefault(); $('search').focus(); }
  else if (e.key === 'j' && n){ qFocus = Math.min(n - 1, qFocus + 1); markFocus(); }
  else if (e.key === 'k' && n){ qFocus = Math.max(0, qFocus - 1); markFocus(); }
  else if (e.key === 'x' && n){ var id = R.queue[qFocus]; setReviewed(id, !reviewed[id]); }
  else if (e.key === 'Enter' && n && tag !== 'BUTTON' && !(e.target.classList && e.target.classList.contains('hk-h'))){ openHunk(R.queue[qFocus]); }
  else if (e.key === 't'){ $('themeBtn').click(); }
});

/* ---------------- convergence chart ---------------- */
var SERIES = [
  {key:'f1', label:'F1 (train)', color:'--s1', src:'tr', dash:null},
  {key:'precision', label:'Precision (train)', color:'--s2', src:'tr', dash:null},
  {key:'recall', label:'Recall (train)', color:'--s3', src:'tr', dash:null},
  {key:'f1', label:'F1 (validation)', color:'--s1', src:'va', dash:'5 4'},
  {key:'hunk_f1', label:'Hunk F1 (train)', color:'--s7', src:'tr', dash:'2 3'}
];
function renderConv(){
  var box = $('conv'); box.textContent = '';
  var lg = $('convLegend'); lg.textContent = '';
  if (!HC || !HC.trajectory.length){ box.appendChild(el('div', {class:'empty', text:'No hill-climb trajectory.'})); return; }
  var T = HC.trajectory, W = Math.max(480, box.clientWidth - 16), H = 250, m = {l:38, r:16, t:12, b:26};
  $('convSub').textContent = T.length - 1 + ' iterations · ' + (HC.config.restarts) + ' restarts · ' + HC.elapsed_sec + 's';
  SERIES.forEach(function(s){ lg.appendChild(el('span', null, [el('i', {style:'border-top-color:var(' + s.color + ');' + (s.dash ? 'border-top-style:dashed' : '')}), s.label])); });
  var svg = sv('svg', {viewBox:'0 0 ' + W + ' ' + H, height: H, role:'img', 'aria-label':'Hill-climb convergence: F1, precision and recall per iteration'});
  var x = function(i){ return m.l + (W - m.l - m.r) * i / Math.max(1, T.length - 1); };
  var y = function(v){ return m.t + (H - m.t - m.b) * (1 - v); };
  var grid = sv('g', {class:'grid'}), axis = sv('g', {class:'axis'});
  [0, .25, .5, .75, 1].forEach(function(v){ grid.appendChild(sv('line', {x1:m.l, x2:W - m.r, y1:y(v), y2:y(v)})); axis.appendChild(sv('text', {x:m.l - 8, y:y(v) + 3.5, 'text-anchor':'end'}, [v.toFixed(2)])); });
  var lastR = 0;
  T.forEach(function(t, i){ if (t.r !== lastR){ lastR = t.r; grid.appendChild(sv('line', {x1:x(i), x2:x(i), y1:m.t, y2:H - m.b, 'stroke-dasharray':'2 4'})); axis.appendChild(sv('text', {x:x(i) + 4, y:m.t + 10}, ['restart ' + (t.r + 1)])); } });
  var ticks = 6; for (var k = 0; k <= ticks; k++){ var ii = Math.round(k*(T.length - 1)/ticks); axis.appendChild(sv('text', {x:x(ii), y:H - 8, 'text-anchor':'middle'}, [String(ii)])); }
  svg.appendChild(grid); svg.appendChild(axis);
  SERIES.forEach(function(s){
    var d = T.map(function(t, i){ return (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(t[s.src][s.key]).toFixed(1); }).join(' ');
    var p = sv('path', {d:d, fill:'none', stroke: css(s.color), 'stroke-width':2, 'stroke-linejoin':'round', 'stroke-linecap':'round'}); if (s.dash) p.setAttribute('stroke-dasharray', s.dash);
    svg.appendChild(p);
  });
  // baseline + final markers with direct labels
  [[0, 'baseline'], [T.length - 1, 'tuned']].forEach(function(p){ var t = T[p[0]];
    svg.appendChild(sv('circle', {cx:x(p[0]), cy:y(t.tr.f1), r:4.5, fill: css('--s1'), stroke: css('--surface'), 'stroke-width':2}));
    svg.appendChild(sv('text', {x: x(p[0]) + (p[0] ? -8 : 8), y: y(t.tr.f1) + (p[0] ? -9 : 17), 'text-anchor': p[0] ? 'end' : 'start', fill: css('--text-2'), 'font-size':'11'}, [p[1] + ' F1 ' + t.tr.f1.toFixed(3)])); });
  var cross = sv('line', {y1:m.t, y2:H - m.b, stroke: css('--text-3'), 'stroke-width':1, opacity:0}); svg.appendChild(cross);
  var hit = sv('rect', {x:m.l, y:m.t, width:W - m.l - m.r, height:H - m.t - m.b, fill:'transparent'});
  hit.addEventListener('mousemove', function(e){
    var r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width, i = Math.round((px - m.l) / (W - m.l - m.r) * (T.length - 1)); i = Math.max(0, Math.min(T.length - 1, i));
    var t = T[i]; cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('opacity', 1);
    showTip(e, i === 0 ? 'baseline' : 'restart ' + (t.r + 1) + ' · iter ' + t.i, [['F1 train / val', fmt(t.tr.f1, 3) + ' / ' + fmt(t.va.f1, 3)], ['precision', fmt(t.tr.precision, 3)], ['recall', fmt(t.tr.recall, 3)], ['hunk F1', fmt(t.tr.hunk_f1, 3)], ['objective', fmt(t.o, 4)]]);
  });
  hit.addEventListener('mouseleave', function(){ cross.setAttribute('opacity', 0); hideTip(); });
  svg.appendChild(hit);
  box.appendChild(svg);

  var wd = $('wd'); wd.textContent = '';
  var rows = HC.weight_deltas.slice(0, 8), mx = 0.0001; rows.forEach(function(r){ mx = Math.max(mx, Math.abs(r.relative)); });
  rows.forEach(function(r){
    var w = 50 * Math.abs(r.relative) / mx, pos = r.relative >= 0;
    var bar = el('i', {style:'left:' + (pos ? 50 : 50 - w) + '%;width:' + w.toFixed(2) + '%;background:var(' + (pos ? '--s1' : '--s8') + ')'});
    wd.appendChild(el('div', {class:'r'}, [el('code', {text: r.param}), el('div', {class:'track', title: (pos ? '+' : '') + r.delta}, [bar]), el('span', {class:'v', text: fmt(r.baseline, r.baseline > 2 ? 0 : 2) + ' → ' + fmt(r.tuned, r.tuned > 2 ? 1 : 2)})]));
  });
}

/* ---------------- benchmark table ---------------- */
function renderEval(){
  var t = $('mtable'); t.textContent = '';
  if (!HC){ t.appendChild(el('tbody', null, [el('tr', null, [el('td', {text:'No hill-climb report.'})])])); return; }
  $('suiteSub').textContent = (HC.suite.repos || []).join(' + ');
  var head = el('tr', null, ['Rules · split', 'Prec.', 'Recall', 'F1', 'FPR', 'Hunk F1', 'Load'].map(function(h){ return el('th', {text:h}); }));
  var tb = el('tbody');
  [['Baseline · val', HC.baseline.val, ''], ['Tuned · val', HC.tuned.val, 'tuned'], ['Baseline · all', HC.baseline.all, ''], ['Tuned · all', HC.tuned.all, 'tuned']].forEach(function(r){
    var mm = r[1]; tb.appendChild(el('tr', {class:r[2]}, [el('td', {text:r[0]}), el('td', {class:'num', text:fmt(mm.precision)}), el('td', {class:'num', text:fmt(mm.recall)}), el('td', {class:'num', text:fmt(mm.f1)}), el('td', {class:'num', text:fmt(mm.fpr)}), el('td', {class:'num', text:fmt(mm.hunk_f1)}), el('td', {class:'num', text:pct(mm.review_load)})]));
  });
  if (HC.cv){ [['Baseline · CV', HC.cv.baseline, ''], ['Tuned · CV', HC.cv.tuned, 'tuned']].forEach(function(r){ var mm = r[1];
    tb.appendChild(el('tr', {class:r[2]}, [el('td', {text:r[0] + ' (' + HC.cv.folds + '-fold)'}), el('td', {class:'num', text:fmt(mm.precision)}), el('td', {class:'num', text:fmt(mm.recall)}), el('td', {class:'num', text:fmt(mm.f1)}), el('td', {class:'num', text:fmt(mm.fpr)}), el('td', {text:'–'}), el('td', {text:'–'})])); }); }
  t.appendChild(el('thead', null, [head])); t.appendChild(tb);
  var box = $('cases'); box.textContent = '';
  if (!SUITE || !HC.predictions) return;
  var pb = {}, pt = {}; HC.predictions.baseline.forEach(function(p){ pb[p.id] = p; }); HC.predictions.tuned.forEach(function(p){ pt[p.id] = p; });
  box.appendChild(el('div', {class:'case', style:'position:sticky;top:0;background:var(--surface);z-index:1'}, [el('span', {class:'eyebrow', text:'Kind'}), el('span', {class:'eyebrow', text:'Commit'}), el('span', {class:'eyebrow', text:'Base'}), el('span', {class:'eyebrow', text:'Tuned'})]));
  SUITE.cases.slice().sort(function(a,b){ return (b.label - a.label) || ((pt[b.id] ? pt[b.id].score : 0) - (pt[a.id] ? pt[a.id].score : 0)); }).forEach(function(c){
    function cell(p){ if (!p) return el('span', {class:'no', text:'–'}); var ok = p.flagged === !!c.label; return el('span', {class: 'num ' + (ok ? (c.label ? 'yes' : 'no') : 'bad'), text: (p.flagged ? '⚑ ' : '· ') + p.score.toFixed(0), title: ok ? 'correct' : (c.label ? 'missed bug' : 'false positive')}); }
    box.appendChild(el('div', {class:'case'}, [el('span', {class:'k', text: c.kind.replace('_', ' ').toUpperCase()}), el('span', {class:'s', title: c.subject}, [el('code', {text: c.id.split('@')[1]}), c.subject]), cell(pb[c.id]), cell(pt[c.id])]));
  });
}

function renderFoot(){
  var f = $('foot'); f.textContent = '';
  f.appendChild(el('span', {text: 'pr-risk-reviewer v' + DATA.version}));
  f.appendChild(el('span', {text: 'generated ' + R.generated_at}));
  f.appendChild(el('span', {text: 'thresholds: MUST ≥ ' + fmt(R.rules.must_review, 1) + ' · SPOT ≥ ' + fmt(R.rules.spot_check, 1) + ' · PR gate ≥ ' + fmt(R.rules.pr_gate, 1)}));
  f.appendChild(el('span', {text: 'import graph: ' + S.graph.files + ' files / ' + S.graph.edges + ' edges'}));
  f.appendChild(el('span', {text: 'offline · zero dependencies'}));
}

function renderThemed(){ renderKpis(); renderHeat(); renderConv(); }
buildChips(); renderList(); renderQueue(); renderEval(); renderFoot(); renderThemed();
var rt; addEventListener('resize', function(){ clearTimeout(rt); rt = setTimeout(function(){ renderHeat(); renderConv(); }, 120); });
window.__PRR_READY__ = true;
})();
</script>
</body>
</html>
"""
