"""
frontend/streamlit_app.py — AI Interview Preparation Platform UI
Run with: streamlit run frontend/streamlit_app.py
"""

import streamlit as st
import requests
import json
import os
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Optional, Dict, Any

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="AI Interview Prep",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .kpi-card {
    background: var(--background-color, #f8f9fa);
    border-left: 4px solid #667eea;
    border-radius: 8px; padding: 1rem 1.2rem; margin-bottom: 0.5rem;
  }
  .kpi-value { font-size: 2rem; font-weight: 700; color: #667eea; }
  .kpi-label { font-size: 0.85rem; color: #6c757d; margin-top: 2px; }
  .badge-green  { background:#d4edda; color:#155724; padding:2px 10px; border-radius:20px; font-size:.8em; }
  .badge-yellow { background:#fff3cd; color:#856404; padding:2px 10px; border-radius:20px; font-size:.8em; }
  .badge-red    { background:#f8d7da; color:#721c24; padding:2px 10px; border-radius:20px; font-size:.8em; }
  .section-header { font-size:1.1rem; font-weight:600; margin:1.2rem 0 0.6rem; border-bottom:1px solid #eee; padding-bottom:4px; }
  .feedback-box { background:#f0f4ff; border:1px solid #667eea; padding:1rem; border-radius:8px; margin-top:.8rem; }
  .tag { display:inline-block; background:#e9ecef; padding:2px 9px; border-radius:16px; font-size:.78em; margin:2px; }
  .trend-up   { color:#28a745; font-weight:600; }
  .trend-down { color:#dc3545; font-weight:600; }
  .trend-flat { color:#6c757d; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────────────────

def api_post(endpoint, data=None, files=None, timeout=60):
    try:
        if files:
            r = requests.post(f"{API_BASE}{endpoint}", data=data, files=files, timeout=timeout)
        else:
            r = requests.post(f"{API_BASE}{endpoint}", json=data, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Backend not running. Start with: uvicorn backend.main:app --reload")
    except requests.exceptions.HTTPError as e:
        st.error(f"API {e.response.status_code}: {e.response.text[:300]}")
    except Exception as e:
        st.error(f"Error: {e}")
    return None


def api_get(endpoint, params=None, timeout=60):
    try:
        r = requests.get(f"{API_BASE}{endpoint}", params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Backend not running.")
    except requests.exceptions.HTTPError as e:
        st.error(f"API {e.response.status_code}: {e.response.text[:300]}")
    except Exception as e:
        st.error(f"Error: {e}")
    return None


def score_badge(score, scale=100):
    pct = score / scale * 100 if scale != 100 else score
    if pct >= 70:   return f'<span class="badge-green">  {score:.0f}  </span>'
    elif pct >= 45: return f'<span class="badge-yellow"> {score:.0f} </span>'
    else:           return f'<span class="badge-red">    {score:.0f}  </span>'


def trend_icon(trend):
    return {"improving": "📈", "declining": "📉", "stable": "➡️"}.get(trend, "➡️")


# ── Session state ─────────────────────────────────────────────────────────────

for k, v in {
    "candidate_email": None, "candidate_name": None,
    "session_id": None, "current_question": None,
    "assessment_active": False, "last_eval": None, "hints_used": 0,
    "voice_question": "", "voice_result": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🤖 Interview Prep")
    st.divider()
    st.markdown("### 👤 Profile")
    name  = st.text_input("Full Name",   value=st.session_state.candidate_name  or "")
    email = st.text_input("Email",       value=st.session_state.candidate_email or "")
    role  = st.text_input("Target Role", placeholder="e.g. Backend Engineer")

    if st.button("Register / Login", type="primary", use_container_width=True):
        if name and email:
            r = api_post("/candidate/register", {"name": name, "email": email, "target_role": role})
            if r:
                st.session_state.candidate_email = email
                st.session_state.candidate_name  = name
                st.success(f"✅ Welcome, {name}!")
                st.rerun()
        else:
            st.warning("Name and email required.")

    if st.session_state.candidate_email:
        st.success(f"🟢 **{st.session_state.candidate_name}**")

    st.divider()
    page = st.radio("Navigate", [
        "📊 Analytics Dashboard",
        "🏠 Overview",
        "📄 Resume Screening",
        "💻 Technical Assessment",
        "📈 My Insights",
        "🗺️ Learning Roadmap",
        "🎙️ Communication Eval",
    ], label_visibility="collapsed")


def require_login():
    if not st.session_state.candidate_email:
        st.info("👈 Register or login in the sidebar first.")
        st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

if page == "📊 Analytics Dashboard":
    st.markdown("## 📊 Analytics Dashboard")
    require_login()

    with st.spinner("Loading analytics..."):
        data = api_get("/analytics/summary", {"email": st.session_state.candidate_email})

    if not data or "error" in data:
        st.warning("No data yet. Complete some activities first!")
        st.stop()

    c    = data.get("candidate", {})
    ov   = data.get("overview", {})
    res  = data.get("resume", {})
    asmn = data.get("assessment", {})
    comm = data.get("communication", {})
    road = data.get("roadmap", {})

    # ── Top row: identity + health ─────────────────────────────────────────
    col_id, col_health = st.columns([2, 1])
    with col_id:
        st.markdown(f"""
        ### 👋 {c.get('name', '')}
        **Role:** {c.get('target_role') or 'Not set'} &nbsp;|&nbsp;
        **Difficulty:** `{c.get('current_difficulty','easy').title()}` &nbsp;|&nbsp;
        **Stage:** `{c.get('roadmap_stage','beginner').title()}` &nbsp;|&nbsp;
        **Member since:** {c.get('member_since','')}
        """)
    with col_health:
        health = ov.get("overall_health_score", 0)
        trend  = ov.get("assessment_trend", "stable")
        st.markdown(f"""
        <div class="kpi-card" style="text-align:center">
          <div class="kpi-value">{health:.0f}<span style="font-size:1rem">/100</span></div>
          <div class="kpi-label">Overall Health Score</div>
          <div style="margin-top:4px">{trend_icon(trend)} <span class="trend-{'up' if trend=='improving' else 'down' if trend=='declining' else 'flat'}">{trend.title()}</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ── KPI row ────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)

    with k1:
        st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{res.get('total_analyses',0)}</div>
        <div class="kpi-label">Resumes Analysed</div></div>""", unsafe_allow_html=True)

    with k2:
        st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{asmn.get('total_questions',0)}</div>
        <div class="kpi-label">Questions Solved</div></div>""", unsafe_allow_html=True)

    with k3:
        acc = asmn.get("accuracy_pct", 0)
        st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{acc:.0f}%</div>
        <div class="kpi-label">Accuracy Rate</div></div>""", unsafe_allow_html=True)

    with k4:
        st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{comm.get('total_assessments',0)}</div>
        <div class="kpi-label">Comm. Assessments</div></div>""", unsafe_allow_html=True)

    with k5:
        st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{road.get('completed_topics',0)}</div>
        <div class="kpi-label">Topics Completed</div></div>""", unsafe_allow_html=True)

    with k6:
        rp = road.get("completion_pct", 0)
        st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{rp:.0f}%</div>
        <div class="kpi-label">Roadmap Progress</div></div>""", unsafe_allow_html=True)

    st.divider()

    # ── Score trends chart ─────────────────────────────────────────────────
    timeline = data.get("service_scores_timeline", [])
    if timeline:
        st.markdown("### 📈 Score Trends Over Time")
        df = pd.DataFrame(timeline)

        colors = {"resume": "#667eea", "assessment": "#28a745", "communication": "#fd7e14"}
        fig = go.Figure()

        for svc in df["service"].unique():
            sub = df[df["service"] == svc].sort_values("date")
            fig.add_trace(go.Scatter(
                x=sub["date"], y=sub["score"],
                mode="lines+markers",
                name=svc.title(),
                line=dict(color=colors.get(svc, "#888"), width=2),
                marker=dict(size=6),
                hovertemplate=f"<b>{svc.title()}</b><br>Score: %{{y:.0f}}<br>%{{x}}<extra></extra>",
            ))

        fig.update_layout(
            height=300, margin=dict(t=10, b=40),
            yaxis=dict(range=[0, 105], title="Score (0–100)"),
            xaxis_title="Date",
            legend=dict(orientation="h", y=1.1),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Complete activities to see your score trends here.")

    st.divider()

    # ── Service breakdown row ──────────────────────────────────────────────
    col_r, col_a, col_c = st.columns(3)

    # Resume card
    with col_r:
        st.markdown("#### 📄 Resume Screening")
        ls = res.get("latest_score")
        bs = res.get("best_score", 0)
        av = res.get("avg_score", 0)
        rec = res.get("latest_recommendation", "—")

        c1, c2 = st.columns(2)
        c1.metric("Latest", f"{ls:.0f}" if ls else "—")
        c2.metric("Best",   f"{bs:.0f}")
        st.metric("Average", f"{av:.1f}")
        st.markdown(f"**Last result:** `{rec}`")

        # Mini sparkline
        series = res.get("series", [])
        if len(series) > 1:
            fig_s = go.Figure(go.Scatter(
                x=[s["date"] for s in series],
                y=[s["score"] for s in series],
                mode="lines+markers",
                line=dict(color="#667eea", width=2),
                marker=dict(size=5),
            ))
            fig_s.update_layout(height=120, margin=dict(t=0,b=0,l=0,r=0),
                                xaxis=dict(visible=False), yaxis=dict(range=[0,105]),
                                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_s, use_container_width=True)

    # Assessment card
    with col_a:
        st.markdown("#### 💻 Technical Assessment")
        la = asmn.get("latest_score")
        ba = asmn.get("best_score", 0)
        aa = asmn.get("avg_score", 0)

        c1, c2 = st.columns(2)
        c1.metric("Latest", f"{la:.0f}" if la else "—")
        c2.metric("Best",   f"{ba:.0f}")
        st.metric("Avg Score (×10)", f"{aa*10:.0f}")

        dd = asmn.get("difficulty_distribution", {})
        if any(dd.values()):
            fig_d = go.Figure(go.Bar(
                x=list(dd.keys()), y=list(dd.values()),
                marker_color=["#28a745", "#ffc107", "#dc3545"],
            ))
            fig_d.update_layout(height=120, margin=dict(t=0,b=0,l=0,r=0),
                                xaxis_title="", yaxis_title="",
                                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_d, use_container_width=True)

        if asmn.get("weak_topics"):
            st.markdown("**Weak:** " + " ".join(f'<span class="tag">{t}</span>' for t in asmn["weak_topics"]),
                        unsafe_allow_html=True)
        if asmn.get("strong_topics"):
            st.markdown("**Strong:** " + " ".join(f'<span class="tag">{t}</span>' for t in asmn["strong_topics"]),
                        unsafe_allow_html=True)

    # Communication card
    with col_c:
        st.markdown("#### 🎙️ Communication")
        lc = comm.get("latest_score")
        bc = comm.get("best_score", 0)
        ac = comm.get("avg_score", 0)

        c1, c2 = st.columns(2)
        c1.metric("Latest", f"{lc:.1f}/10" if lc else "—")
        c2.metric("Best",   f"{bc:.1f}/10")
        st.markdown(f"🎤 Voice: **{comm.get('voice_sessions',0)}** &nbsp; 📝 Text: **{comm.get('text_sessions',0)}**")

        bk = comm.get("latest_breakdown", {})
        if bk:
            cats   = ["Grammar", "Clarity", "Confidence", "Technical", "Conciseness"]
            values = [bk.get("grammar",0), bk.get("clarity",0), bk.get("confidence",0),
                      bk.get("technical",0), bk.get("conciseness",0)]
            fig_r = go.Figure(go.Scatterpolar(
                r=values + [values[0]], theta=cats + [cats[0]],
                fill="toself",
                fillcolor="rgba(253,126,20,0.2)",
                line_color="#fd7e14",
            ))
            fig_r.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0,10])),
                height=180, margin=dict(t=10,b=10,l=10,r=10),
                showlegend=False,
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_r, use_container_width=True)

    st.divider()

    # ── Roadmap progress bar ───────────────────────────────────────────────
    st.markdown("#### 🗺️ Roadmap Progress")
    rp = road.get("completion_pct", 0)
    rc = road.get("completed_topics", 0)
    rt = road.get("total_topics", 0)
    st.progress(rp / 100, text=f"{rc}/{rt} topics · {rp:.0f}% complete · Stage: **{road.get('current_stage','beginner').title()}**")

    # ── Progress quality table ─────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📋 Activity Feed (Latest Scores)")
    all_scores = data.get("service_scores_timeline", [])
    if all_scores:
        recent = sorted(all_scores, key=lambda x: x["date"], reverse=True)[:15]
        rows = []
        for s in recent:
            icon = "📄" if s["service"]=="resume" else "💻" if s["service"]=="assessment" else "🎙️"
            trend = "⬆️" if s.get("improved") else ""
            rows.append({
                "Service":  f"{icon} {s['service'].title()}",
                "Score":    f"{s['score']:.0f}/100",
                "Label":    s.get("label","")[:50],
                "Date":     s["date"],
                "Progress": trend,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No scored activities yet.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🏠 Overview":
    st.markdown("## 🏠 Overview")
    require_login()

    profile = api_get(f"/candidate/{st.session_state.candidate_email}")
    if not profile:
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions",       profile.get("total_sessions", 0))
    c2.metric("Avg Score",      f"{profile.get('avg_score',0):.1f}/10")
    c3.metric("Difficulty",     profile.get("current_difficulty","easy").title())
    c4.metric("Roadmap Stage",  profile.get("roadmap_stage","beginner").title())

    st.divider()
    st.markdown("""
    | Page | What you can do |
    |------|----------------|
    | 📊 Analytics Dashboard | Full progress metrics, trends, breakdowns |
    | 📄 Resume Screening | Upload resume + JD → instant skill-match analysis |
    | 💻 Technical Assessment | Adaptive DSA questions with AI evaluation |
    | 📈 My Insights | RAG-based weakness analysis + improvement plan |
    | 🗺️ Learning Roadmap | Track topics, get AI study suggestions |
    | 🎙️ Communication Eval | Voice or text communication scoring |
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: RESUME SCREENING (no RAG — direct LLM)
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📄 Resume Screening":
    st.markdown("## 📄 Resume Screening")
    st.caption("Direct LLM analysis — no RAG. Upload resume + JD in one step.")
    require_login()

    tab_upload, tab_rerun, tab_history = st.tabs(["Upload & Analyze", "Re-analyze Stored", "History"])

    with tab_upload:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("**Upload Resume**")
            uploaded_file = st.file_uploader("PDF, DOCX, or TXT", type=["pdf","docx","txt"])
        with col2:
            st.markdown("**Job Description**")
            jd_text = st.text_area("Paste full JD here", height=200,
                                   placeholder="We are looking for a Backend Engineer with Python, FastAPI...")

        if st.button("🔍 Analyze Now", type="primary"):
            if not uploaded_file:
                st.warning("Please upload a resume file.")
            elif not jd_text or len(jd_text) < 50:
                st.warning("JD must be at least 50 characters.")
            else:
                with st.spinner("Analysing resume with AI..."):
                    result = api_post(
                        "/resume/upload-and-analyze",
                        data={"candidate_email": st.session_state.candidate_email, "jd_text": jd_text},
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                    )
                if result:
                    score = result.get("match_score", 0)
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=score,
                        title={"text": "Skill Match Score"},
                        gauge={"axis": {"range": [0,100]}, "bar": {"color": "#667eea"},
                               "steps": [{"range":[0,40],"color":"#ffcdd2"},
                                         {"range":[40,70],"color":"#fff9c4"},
                                         {"range":[70,100],"color":"#c8e6c9"}]},
                    ))
                    fig.update_layout(height=250, margin=dict(t=30,b=0))
                    st.plotly_chart(fig, use_container_width=True)

                    rec = result.get("hiring_recommendation","")
                    st.markdown(f"**Recommendation:** `{rec}`")

                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**✅ Matched Skills**")
                        for s in result.get("matched_skills", []):
                            st.markdown(f"- {s}")
                    with c2:
                        st.markdown("**❌ Missing Skills**")
                        for s in result.get("missing_skills", []):
                            st.markdown(f"- {s}")

                    st.markdown("**Explanation**")
                    st.markdown(f'<div class="feedback-box">{result.get("explanation","")}</div>',
                                unsafe_allow_html=True)

    with tab_rerun:
        jd2 = st.text_area("New Job Description (uses stored resume)", height=150)
        if st.button("Re-analyze", type="primary"):
            if len(jd2.strip()) < 50:
                st.warning("JD too short.")
            else:
                with st.spinner("Analysing..."):
                    result = api_post("/resume/analyze-text", {
                        "candidate_email": st.session_state.candidate_email,
                        "jd_text": jd2,
                    })
                if result:
                    st.metric("Match Score", f"{result.get('match_score',0):.0f}/100")
                    st.markdown(f"**Recommendation:** `{result.get('hiring_recommendation','')}`")
                    st.markdown(f'<div class="feedback-box">{result.get("explanation","")}</div>',
                                unsafe_allow_html=True)

    with tab_history:
        hist = api_get("/resume/history", {"email": st.session_state.candidate_email})
        if hist:
            for h in hist:
                with st.expander(f"Score: {h['match_score']:.0f} — {h['recommendation']} — {h['analyzed_at'][:10]}"):
                    st.markdown(f"**JD Preview:** {h['jd_snippet'][:200]}...")
                    st.markdown("**Matched:** " + ", ".join(h.get("matched_skills",[])[:5]))
                    st.markdown("**Missing:** " + ", ".join(h.get("missing_skills",[])[:5]))
        else:
            st.info("No resume analyses yet.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: TECHNICAL ASSESSMENT
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "💻 Technical Assessment":
    st.markdown("## 💻 Technical Assessment")
    require_login()

    if not st.session_state.assessment_active:
        topic_pref = st.text_input("Topic preference (optional)",
                                   placeholder="graphs, dynamic programming, trees...")
        if st.button("🚀 Start Assessment", type="primary"):
            with st.spinner("Fetching question..."):
                result = api_post("/assessment/start", {
                    "candidate_email":  st.session_state.candidate_email,
                    "topic_preference": topic_pref or None,
                })
            if result:
                st.session_state.session_id        = result["session_id"]
                st.session_state.current_question  = result
                st.session_state.assessment_active = True
                st.session_state.hints_used        = 0
                st.session_state.last_eval         = None
                st.rerun()

    else:
        q = st.session_state.current_question
        diff_icons = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}
        diff       = q.get("difficulty", "easy")

        st.markdown(f"### {diff_icons.get(diff,'⚪')} {q.get('title','')} — `{diff.title()}`")
        tags_html = " ".join(f'<span class="tag">{t}</span>' for t in q.get("tags",[]))
        st.markdown(tags_html, unsafe_allow_html=True)
        st.divider()
        st.markdown(q.get("question",""))
        if q.get("example"):
            with st.expander("💡 Example"):
                st.code(q["example"])

        col_h, col_end = st.columns([3,1])
        with col_h:
            if st.button(f"💡 Hint (used: {st.session_state.hints_used})"):
                st.session_state.hints_used += 1
                hr = api_get("/assessment/hint", {
                    "question_id": q["question_id"],
                    "hint_level": min(st.session_state.hints_used, 3),
                })
                if hr:
                    st.info(f"**Hint {st.session_state.hints_used}:** {hr['hint']}")
        with col_end:
            if st.button("❌ End"):
                st.session_state.assessment_active = False
                st.rerun()

        answer = st.text_area("Your Answer / Code:", height=250,
                              key=f"ans_{q.get('question_id')}",
                              placeholder="# Approach:\n# Time: O(?)\n# Space: O(?)\n\ndef solution():\n    pass")

        if st.button("📤 Submit Answer", type="primary"):
            if len(answer.strip()) < 10:
                st.warning("Write a more complete answer.")
            else:
                with st.spinner("Evaluating..."):
                    ev = api_post("/assessment/answer", {
                        "candidate_email": st.session_state.candidate_email,
                        "session_id":      st.session_state.session_id,
                        "question_id":     q["question_id"],
                        "answer":          answer,
                        "hints_used":      st.session_state.hints_used,
                    })
                if ev:
                    st.session_state.last_eval = ev
                    st.rerun()

        if st.session_state.last_eval:
            ev = st.session_state.last_eval
            st.divider()
            st.markdown("### 📊 Results")
            c1, c2, c3 = st.columns(3)
            c1.metric("Score",      f"{ev.get('score',0):.1f}/10")
            c2.metric("Correct",    "✅ Yes" if ev.get("is_correct") else "❌ No")
            c3.metric("Next Level", ev.get("next_difficulty","").title())
            st.caption(ev.get("difficulty_change_reason",""))

            col_s, col_w = st.columns(2)
            with col_s:
                st.markdown("**Strengths**")
                for s in ev.get("strengths",[]): st.markdown(f"- {s}")
            with col_w:
                st.markdown("**Weaknesses**")
                for w in ev.get("weaknesses",[]): st.markdown(f"- {w}")

            st.markdown(f'<div class="feedback-box">{ev.get("feedback","")}</div>', unsafe_allow_html=True)

            if ev.get("optimal_approach"):
                with st.expander("🎯 Optimal Approach"):
                    st.markdown(ev["optimal_approach"])

            if st.button("➡️ Next Question", type="primary"):
                with st.spinner("Fetching next question..."):
                    nxt = api_post("/assessment/start", {"candidate_email": st.session_state.candidate_email})
                if nxt:
                    st.session_state.current_question = nxt
                    st.session_state.hints_used        = 0
                    st.session_state.last_eval         = None
                    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📈 My Insights":
    st.markdown("## 📈 My Performance Insights")
    require_login()

    if st.button("🔄 Generate Insights", type="primary"):
        with st.spinner("Analysing your history..."):
            ins = api_get("/candidate/insights", {"email": st.session_state.candidate_email})
        if ins:
            if not ins.get("has_data"):
                st.info(ins.get("message","No data yet."))
            else:
                c1, c2 = st.columns(2)
                with c1:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number", value=ins.get("overall_score",0),
                        title={"text": "Overall Score"},
                        gauge={"axis":{"range":[0,100]}, "bar":{"color":"#667eea"},
                               "steps":[{"range":[0,40],"color":"#ffcdd2"},
                                        {"range":[40,70],"color":"#fff9c4"},
                                        {"range":[70,100],"color":"#c8e6c9"}]},
                    ))
                    fig.update_layout(height=250, margin=dict(t=30,b=0))
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    icons = {"Interview Ready":"🎉","Almost Ready":"🔥","Needs Work":"📚","Not Ready":"🌱"}
                    rl = ins.get("readiness_level","Not Ready")
                    st.markdown(f"### {icons.get(rl,'📊')} {rl}")
                    st.markdown(ins.get("readiness_prediction",""))
                    st.markdown(f"*{ins.get('history_entries_analyzed',0)} attempts analysed*")

                st.divider()
                col_w, col_s = st.columns(2)
                with col_w:
                    st.markdown("**⚠️ Weak Topics**")
                    for t in ins.get("weak_topics",[]): st.markdown(f"- 🔴 {t}")
                with col_s:
                    st.markdown("**✅ Strong Topics**")
                    for t in ins.get("strong_topics",[]): st.markdown(f"- 🟢 {t}")

                if ins.get("improvement_plan"):
                    st.markdown("**🎯 Improvement Plan**")
                    st.dataframe(pd.DataFrame(ins["improvement_plan"]), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ROADMAP
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🗺️ Learning Roadmap":
    st.markdown("## 🗺️ Learning Roadmap")
    require_login()

    prog = api_get("/roadmap/progress", {"email": st.session_state.candidate_email})
    if prog:
        total = prog.get("total_topics",0)
        done  = prog.get("completed_count",0)
        pct   = done/total*100 if total else 0
        st.progress(pct/100, text=f"{done}/{total} topics — {pct:.0f}% complete")
        st.divider()

        for stage, icon in [("beginner","🌱"),("intermediate","🌿"),("advanced","🌳")]:
            sd = prog.get("stages",{}).get(stage,{})
            with st.expander(f"{icon} {stage.title()} — {sd.get('completed',0)}/{sd.get('total',0)}",
                             expanded=(stage=="beginner")):
                for t in sd.get("topics",[]):
                    c1,c2,c3,c4 = st.columns([0.5,3,1.5,2])
                    c1.markdown("✅" if t["completed"] else "⬜")
                    c2.markdown(f"**{t['topic']}**\n\n{t.get('description','')}")
                    if t.get("score"):
                        c3.markdown(f"{t['score']}%")
                    if not t["completed"]:
                        if c4.button("Mark done", key=f"done_{stage}_{t['topic']}"):
                            api_post("/roadmap/complete", {
                                "candidate_email": st.session_state.candidate_email,
                                "stage": stage, "topic": t["topic"], "score": 75,
                            })
                            st.rerun()

    st.divider()
    if st.button("💡 Get AI Study Suggestions", type="primary"):
        with st.spinner("Generating..."):
            sugg = api_get("/roadmap/suggest", {"email": st.session_state.candidate_email})
        if sugg:
            for r in sugg.get("recommendations",[]):
                st.markdown(f"""
                <div class="kpi-card">
                <b>📘 {r.get('topic','')}</b><br>
                <em>{r.get('reason','')}</em><br>
                💡 {r.get('study_tips','')}
                </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: COMMUNICATION EVAL (Voice + Text)
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🎙️ Communication Eval":
    st.markdown("## 🎙️ Communication Evaluation")
    require_login()

    tab_voice, tab_text, tab_star, tab_history = st.tabs([
        "🎤 Voice Interview", "📝 Text Evaluation", "⭐ STAR Behavioral", "📋 History"
    ])

    # ── VOICE TAB ──────────────────────────────────────────────────────────
    with tab_voice:
        import streamlit.components.v1 as components

        # ── Question generator ─────────────────────────────────────────
        col_opts1, col_opts2, col_gen = st.columns([2, 2, 1])
        with col_opts1:
            v_topic = st.selectbox("Topic", ["general","technical","behavioral",
                                             "system design","leadership"], key="v_topic")
        with col_opts2:
            v_diff  = st.selectbox("Difficulty", ["easy","medium","hard"], key="v_diff")
        with col_gen:
            st.markdown("<div style='margin-top:28px'></div>", unsafe_allow_html=True)
            if st.button("🎲 Get Question", use_container_width=True):
                with st.spinner("Generating…"):
                    qr = api_get("/communication/question",
                                 {"topic": v_topic, "difficulty": v_diff})
                if qr:
                    st.session_state["voice_question"] = qr["question"]
                    st.session_state["voice_result"]   = None   # clear old result

        # ── Show question ──────────────────────────────────────────────
        question_text   = st.session_state.get("voice_question", "")
        context_voice   = question_text[:120] if question_text else "technical interview answer"

        if question_text:
            st.markdown(
                f'<div style="background:#f0f4ff;border-left:4px solid #667eea;'
                f'padding:1rem 1.2rem;border-radius:8px;margin:0.8rem 0;font-size:1rem;color:#2c3e50;">'
                f'🎤 <b>Your Question:</b><br><br>{question_text}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("Click **Get Question** above to receive a question, then record your answer below.")

        st.divider()
        st.markdown("### 🎙️ Record Your Answer")

        # ── Embedded browser recorder ──────────────────────────────────
        # Reads voice_recorder.html and injects per-session config
        recorder_html_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "voice_recorder.html"
        )
        try:
            with open(recorder_html_path, "r", encoding='utf-8') as f:
                recorder_html = f.read()
        except FileNotFoundError:
            recorder_html = "<p style='color:red'>voice_recorder.html not found next to streamlit_app.py</p>"

        # Inject candidate email, context, and API base into the iframe JS
        recorder_html = recorder_html.replace(
            "</script>",
            f"""
  // Config injected by Streamlit
  window._candidateEmail   = {json.dumps(st.session_state.candidate_email or "")};
  window._recordingContext = {json.dumps(context_voice)};
  window._apiBase          = {json.dumps(API_BASE)};
</script>""",
            1,   # replace only the last </script>
        )

        # Listen for postMessage result from the recorder iframe
        # We embed a thin JS bridge that relays the result into a hidden Streamlit input
        bridge_html = """
<script>
window.addEventListener("message", function(e) {
  if (e.data && e.data.type === "voice_result") {
    // Store result in sessionStorage so the page can read it on next rerun
    sessionStorage.setItem("voice_result", JSON.stringify(e.data.data));
    // Trigger Streamlit rerun by clicking a hidden button
    const btn = window.parent.document.querySelector('[data-testid="voice_trigger_btn"]');
    if (btn) btn.click();
  }
});
</script>
"""
        # Render the recorder + bridge
        st.iframe(recorder_html + bridge_html, height=290)

        st.caption("🔒 Audio stays in your browser and is sent directly to your local backend — nothing goes to the cloud unless you use OpenAI Whisper.")

        # ── Manual fallback: file upload ───────────────────────────────
        with st.expander("📁 Or upload an existing audio file instead"):
            audio_file = st.file_uploader(
                "Upload audio (WebM, MP3, WAV, OGG, M4A)",
                type=["webm","mp3","wav","ogg","m4a","mp4"],
                key="voice_upload",
            )
            if audio_file and st.button("📊 Evaluate Uploaded File", key="eval_upload"):
                with st.spinner("Transcribing + evaluating…"):
                    result = api_post(
                        "/communication/evaluate-voice",
                        data={"candidate_email": st.session_state.candidate_email,
                              "context": context_voice},
                        files={"audio": (audio_file.name,
                                         audio_file.getvalue(),
                                         audio_file.type)},
                    )
                if result:
                    st.session_state["voice_result"] = result

        # ── Display results ────────────────────────────────────────────
        result = st.session_state.get("voice_result")
        if result:
            st.divider()
            st.markdown("### 📊 Evaluation Results")

            # Transcript box
            transcript = result.get("transcript","")
            if transcript:
                st.markdown("**📝 What we heard:**")
                st.markdown(
                    f'<div style="background:#f8f9fa;border:1px solid #dee2e6;'
                    f'padding:1rem;border-radius:8px;font-style:italic;margin-bottom:1rem;color:#2c3e50;">'
                    f'"{transcript}"</div>',
                    unsafe_allow_html=True,
                )
                st.caption(f"Word count: {result.get('text_length_words', len(transcript.split()))}")

            # Score metrics row
            mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
            mc1.metric("Overall",     f"{result.get('overall_score',0):.1f}/10")
            mc2.metric("Grammar",     f"{result.get('grammar_score',0):.1f}")
            mc3.metric("Clarity",     f"{result.get('clarity_score',0):.1f}")
            mc4.metric("Confidence",  f"{result.get('confidence_score',0):.1f}")
            mc5.metric("Technical",   f"{result.get('technical_articulation_score',0):.1f}")
            mc6.metric("Conciseness", f"{result.get('conciseness_score',0):.1f}")

            # Radar chart
            dims   = ["Grammar","Clarity","Confidence","Technical","Conciseness"]
            scores = [
                result.get("grammar_score",0),
                result.get("clarity_score",0),
                result.get("confidence_score",0),
                result.get("technical_articulation_score",0),
                result.get("conciseness_score",0),
            ]
            fig = go.Figure(go.Scatterpolar(
                r=scores + [scores[0]], theta=dims + [dims[0]],
                fill="toself",
                fillcolor="rgba(102,126,234,0.2)",
                line=dict(color="#667eea", width=2),
                marker=dict(size=5),
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0,10],
                                          tickfont=dict(size=10))),
                showlegend=False, height=340,
                margin=dict(t=20, b=20, l=40, r=40),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Filler words warning
            fillers = result.get("filler_words_detected", [])
            if fillers:
                st.warning(f"⚠️ Filler words detected: **{', '.join(fillers)}** — try to reduce these.")

            # Strengths / improvements
            col_s, col_i = st.columns(2)
            with col_s:
                st.markdown("**💪 Strengths**")
                for s in result.get("strengths", []):
                    st.markdown(f"- {s}")
            with col_i:
                st.markdown("**📈 Improve**")
                for imp in result.get("improvements", []):
                    st.markdown(f"- {imp}")

            # Overall feedback
            if result.get("overall_feedback"):
                st.markdown(
                    f'<div class="feedback-box">{result["overall_feedback"]}</div>',
                    unsafe_allow_html=True,
                )

            # Corrected example
            if result.get("corrected_example"):
                with st.expander("✏️ How it could sound better"):
                    st.markdown(result["corrected_example"])

            # Clear button
            if st.button("🔄 Record Again", key="clear_voice"):
                st.session_state["voice_result"]   = None
                st.session_state["voice_question"] = ""
                st.rerun()

    # ── TEXT TAB ───────────────────────────────────────────────────────────
    with tab_text:
        context_t = st.selectbox("Context", [
            "technical interview answer","system design explanation",
            "behavioral question","project description","general",
        ], key="ctx_text")
        text_input = st.text_area("Type or paste your answer:", height=200,
                                  placeholder="Describe your approach, use technical terms naturally...")

        if st.button("📊 Evaluate", type="primary", key="eval_text"):
            if len(text_input.split()) < 10:
                st.warning("Please write at least 10 words.")
            else:
                with st.spinner("Evaluating..."):
                    result = api_post(
                        f"/communication/evaluate?candidate_email={st.session_state.candidate_email}",
                        {"text": text_input, "context": context_t},
                    )
                if result and not result.get("error"):
                    dims   = ["Grammar","Clarity","Confidence","Technical","Conciseness"]
                    scores = [
                        result.get("grammar_score",0), result.get("clarity_score",0),
                        result.get("confidence_score",0), result.get("technical_articulation_score",0),
                        result.get("conciseness_score",0),
                    ]
                    fig = go.Figure(go.Scatterpolar(
                        r=scores+[scores[0]], theta=dims+[dims[0]],
                        fill="toself", fillcolor="rgba(102,126,234,0.25)", line_color="#667eea",
                    ))
                    fig.update_layout(
                        polar=dict(radialaxis=dict(visible=True,range=[0,10])),
                        title=f"Score: {result.get('overall_score',0):.1f}/10",
                        height=350, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown(f'<div class="feedback-box">{result.get("overall_feedback","")}</div>',
                                unsafe_allow_html=True)
                    if result.get("corrected_example"):
                        with st.expander("✏️ Improved Version"):
                            st.markdown(result["corrected_example"])

    # ── STAR TAB ───────────────────────────────────────────────────────────
    with tab_star:
        q_beh = st.text_input("Behavioral Question", placeholder="Tell me about a time you led a project...")
        a_beh = st.text_area("Your STAR Answer:", height=200,
                             placeholder="Situation: ...\nTask: ...\nAction: ...\nResult: ...")

        if st.button("🎯 Evaluate STAR", type="primary"):
            if not q_beh or not a_beh:
                st.warning("Enter both question and answer.")
            else:
                with st.spinner("Evaluating..."):
                    r = api_post("/communication/behavioral", {
                        "question": q_beh, "answer": a_beh,
                        "candidate_email": st.session_state.candidate_email,
                    })
                if r:
                    fig = px.bar(
                        x=["Situation","Task","Action","Result"],
                        y=[r.get("star_situation",0),r.get("star_task",0),
                           r.get("star_action",0),r.get("star_result",0)],
                        color=[r.get("star_situation",0),r.get("star_task",0),
                               r.get("star_action",0),r.get("star_result",0)],
                        color_continuous_scale="RdYlGn", range_color=[0,10],
                        title=f"STAR Score — Overall: {r.get('overall_score',0):.1f}/10",
                    )
                    fig.update_layout(height=280, coloraxis_showscale=False,
                                     plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown(f'<div class="feedback-box">{r.get("feedback","")}</div>',
                                unsafe_allow_html=True)
                    if r.get("example_improvement"):
                        with st.expander("🎯 Stronger Answer Example"):
                            st.markdown(r["example_improvement"])

    # ── HISTORY TAB ────────────────────────────────────────────────────────
    with tab_history:
        hist = api_get("/communication/history", {"email": st.session_state.candidate_email})
        if hist:
            rows = []
            for h in hist:
                mode_icon = "🎤" if h.get("mode")=="voice" else "📝"
                rows.append({
                    "Mode":       f"{mode_icon} {h.get('mode','').title()}",
                    "Overall":    f"{h.get('overall_score',0):.1f}/10",
                    "Grammar":    f"{h.get('grammar_score',0):.1f}",
                    "Clarity":    f"{h.get('clarity_score',0):.1f}",
                    "Confidence": f"{h.get('confidence_score',0):.1f}",
                    "Context":    (h.get("context","")[:40] + "...") if h.get("context") else "",
                    "Date":       h.get("assessed_at","")[:10],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Score over time chart
            if len(hist) > 1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=[h["assessed_at"][:10] for h in hist],
                    y=[h["overall_score"] for h in hist],
                    mode="lines+markers", line=dict(color="#fd7e14", width=2),
                    name="Overall Score",
                ))
                fig.update_layout(
                    title="Communication Score Over Time",
                    yaxis=dict(range=[0,10.5]), height=280,
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No communication assessments yet.")
