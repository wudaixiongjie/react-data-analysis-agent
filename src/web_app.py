"""Streamlit web UI for the data analysis agent."""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.main import run_query
from src.web_helpers import (
    TASK4_EXAMPLES,
    build_display_result,
    coerce_error_message,
    save_uploaded_csv,
    snapshot_plot_file,
)


st.set_page_config(page_title="Task 4 Data Agent", page_icon="📊", layout="wide")


def _init_state() -> None:
    st.session_state.setdefault("query_input", TASK4_EXAMPLES[1])
    st.session_state.setdefault("latest_display", None)
    st.session_state.setdefault("is_running", False)


def _render_sidebar() -> None:
    st.sidebar.title("TASK 4 示例")
    st.sidebar.caption("点击按钮只填充问题，不会直接运行。")
    for index, example in enumerate(TASK4_EXAMPLES):
        if st.sidebar.button(example, key=f"example_{index}", use_container_width=True):
            st.session_state["query_input"] = example


def _render_tool_trace(tools_called: list[dict]) -> None:
    if not tools_called:
        st.info("本次运行没有记录到工具调用。")
        return
    rows = []
    for order, tool in enumerate(tools_called, start=1):
        rows.append(
            {
                "#": order,
                "name": tool.get("name", ""),
                "status": tool.get("status", ""),
                "latency_ms": tool.get("latency_ms", ""),
                "arguments_preview": tool.get("arguments_preview", ""),
                "observation_preview": tool.get("observation_preview", ""),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_latest_result() -> None:
    display = st.session_state.get("latest_display")
    if not display:
        return

    if display["status"] == "success" and display["fallback_used"]:
        st.warning("Offline fallback")
    elif display["status"] == "success":
        st.success("Online")
    else:
        st.error("Failed")

    st.subheader("最终答案")
    st.write(display.get("answer") or "未返回最终答案。")

    metrics_cols = st.columns(3)
    metrics_cols[0].metric("Latency (ms)", display.get("latency_ms") or 0)
    metrics_cols[1].metric("Run ID", display.get("run_id") or "-")
    metrics_cols[2].metric("Fallback", "Yes" if display.get("fallback_used") else "No")

    st.caption(f"Run Log: {display.get('run_log_path') or '未写入'}")

    if display.get("error") and display.get("status") != "success":
        st.warning(display["error"])

    st.subheader("工具轨迹")
    _render_tool_trace(display.get("tools_called", []))

    if display.get("plot_image_bytes"):
        st.subheader("图表")
        st.image(display["plot_image_bytes"], caption="分析图表", use_container_width=True)
    elif display.get("plot_message"):
        st.info(display["plot_message"])


def main() -> None:
    _init_state()
    _render_sidebar()
    settings = get_settings()

    st.title("LangChain ReAct Data Analysis Agent")
    st.caption("复用统一查询入口，支持默认数据集和自定义 CSV 上传。")

    with st.form("agent_form"):
        data_source = st.radio("数据来源", options=["默认 TASK 4 数据", "上传自定义 CSV"], horizontal=True)
        uploaded_file = None
        if data_source == "上传自定义 CSV":
            uploaded_file = st.file_uploader("上传 CSV 文件", type=["csv"], accept_multiple_files=False)
        query = st.text_area("自然语言问题", key="query_input", height=140)
        require_online = st.checkbox("Require online", value=False)
        submitted = st.form_submit_button("运行", use_container_width=True, disabled=st.session_state["is_running"])

    if submitted:
        st.session_state["is_running"] = True
        try:
            previous_plot = snapshot_plot_file(settings.plot_file)
            if data_source == "上传自定义 CSV":
                data_path = save_uploaded_csv(uploaded_file, settings.outputs_dir)
            else:
                data_path = settings.data_dir / "task4_netflix_data.csv"

            with st.spinner("正在运行 Agent，请稍候..."):
                result = run_query(
                    str(data_path),
                    query,
                    require_online=require_online,
                    emit_logs=False,
                )
            st.session_state["latest_display"] = build_display_result(result, settings.project_root, previous_plot)
        except Exception as exc:  # noqa: BLE001
            st.session_state["latest_display"] = {
                "status": "agent_error",
                "status_label": "Failed",
                "answer": "",
                "fallback_used": False,
                "latency_ms": None,
                "run_id": None,
                "run_log_path": None,
                "plot_path": None,
                "plot_image_bytes": None,
                "plot_message": None,
                "error": coerce_error_message(exc),
                "tools_called": [],
            }
        finally:
            st.session_state["is_running"] = False

    _render_latest_result()


if __name__ == "__main__":
    main()