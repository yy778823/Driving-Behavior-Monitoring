from pathlib import Path

p = Path(r"E:\driver_behavior_monitoring_system\ui\page_console.py")
s = p.read_text(encoding="utf-8")

start_marker = "    meta_main = [\n"
end_marker = "    live()\n\n\nmain()"
i = s.index(start_marker)
j = s.index(end_marker)

new = '''    kb = keyboard_pedal()
    if kb and kb.get("seq") != st.session_state.get("_kb_seq"):
        st.session_state["_kb_seq"] = kb.get("seq")
        held = kb.get("pedal")
        if held in ("accelerate", "brake"):
            st.session_state["_kb_active"] = held
        else:
            st.session_state.pop("_kb_active", None)

    @st.fragment(run_every=0.25)
    def live() -> None:
        meta = [
            f"数据 <b>{n_rows:,}</b> 行" if n_rows else "数据未接入",
            f"模型 <b>v{html.escape(str(version))}</b>",
            f"阈值 <b>{thresholds['level1']:.2f} / {thresholds['level2']:.2f} / {thresholds['level3']:.2f}</b>",
            f'<span class="live"><span class="dot"></span>实时监测 · tick {engine.tick}</span>',
        ]
        topbar(meta, brand=False)
        page_header(
            "实时驾驶控制台",
            "按住踏板改变车速；每帧四节点丢包仿真 → LightGBM 推理 → 风险评分与三级告警。",
            kicker="REAL-TIME DRIVING CONSOLE",
        )

        left, mid, right = st.columns([0.8, 2.35, 1.15], gap="small")

        with left:
            with st.container(border=True):
                st.markdown('<div class="section-title">驾驶输入</div>', unsafe_allow_html=True)
                st.caption("踏板三态：加速 / 滑行 / 刹车（也可用键盘）")

                def _pedal_clicked():
                    st.session_state.pop("_kb_active", None)

                pedal = st.pills(
                    "踏板",
                    options=["accelerate", "coast", "brake"],
                    format_func=lambda value: PEDAL_LABELS[value],
                    default="coast",
                    key="console_pedal",
                    on_change=_pedal_clicked,
                )
                if st.session_state.get("_kb_active"):
                    pedal = st.session_state["_kb_active"]
                steering = st.slider("方向盘", -50, 50, 0, 1, key="console_steer")
                headway = st.slider("目标跟车距离", 5, 50, 26, 1, key="console_headway")
                phone = st.toggle("使用手机", key="console_phone")
                loss_pct = st.selectbox(
                    "节点丢包率",
                    options=[0, 5, 10, 20],
                    index=0,
                    format_func=lambda value: f"{value}%",
                    key="console_loss",
                )
                seed = st.number_input("随机种子", 0, 9999, 42, step=1, key="console_seed")
                with st.expander("链路故障（可选）", expanded=False):
                    forced = st.multiselect(
                        "强制丢失节点",
                        options=["N1", "N2", "N3", "N4"],
                        default=[],
                        key="console_forced",
                    )
                b1, b2 = st.columns(2)
                pause = b1.button(
                    "继续" if engine.paused else "暂停",
                    use_container_width=True,
                    key="console_pause",
                )
                reset = b2.button("重置", use_container_width=True, key="console_reset")
                if pause:
                    engine.paused = not engine.paused
                if reset:
                    engine.reset()
                    st.session_state.pop("_console_engine", None)
                    st.rerun()

        loss = int(loss_pct if loss_pct is not None else 0)
        pedal = pedal or "coast"
        if not engine.paused:
            frame = engine.step(
                pedal=pedal,
                steering=steering,
                headway_target=headway,
                phone=phone,
                loss_rate=loss / 100.0,
                seed=int(seed),
                force_drop_nodes=forced,
            )
        else:
            frame = engine.last_frame
            if frame is None:
                frame = engine.step(
                    pedal=pedal,
                    steering=steering,
                    headway_target=headway,
                    phone=phone,
                    loss_rate=loss / 100.0,
                    seed=int(seed),
                    force_drop_nodes=forced,
                )

        with mid:
            st.markdown(
                '<div class="vpanel"><div class="vhead"><h4>车辆状态</h4>'
                "<span>四组传感器节点 · 10 个特征</span></div>"
                f'<div class="vbody">{_gauge_svg(frame.state.speed_kmph, frame.level)}'
                f"{_group_cards(frame)}</div></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="trend-panel"><div class="trend-head">实时趋势'
                f"<span>最近 {len(engine.history)} 帧 · 4 Hz</span></div>"
                f"{_trend_svg(engine)}"
                '<div class="trend-legend">'
                '<span><i style="background:#22d3ee"></i>车速</span>'
                '<span><i style="background:#ff7a45"></i>风险 R</span>'
                '<span><i style="background:#ffb020"></i>阈值 L1–L3</span>'
                "</div></div>",
                unsafe_allow_html=True,
            )

        with right:
            st.markdown(_risk_panel(frame, thresholds), unsafe_allow_html=True)
            st.markdown(_link_panel(frame), unsafe_allow_html=True)

        with st.expander("告警事件与日志", expanded=False):
            bottom_left, bottom_right = st.columns([3.6, 1.0], gap="medium")
            with bottom_left:
                view = st.radio(
                    "告警视图",
                    options=["实时事件", "历史告警"],
                    index=0,
                    horizontal=True,
                    key="console_log_view",
                    label_visibility="collapsed",
                )
            with bottom_right:
                record = st.button("记录本次告警", use_container_width=True, key="console_record")
                if record and engine.last_alert_record is not None:
                    alert_service.append(engine.last_alert_record)
                    st.success("已写入告警日志")
            if view == "历史告警":
                history = _history_frame(alert_service.log_path)
                if history.empty:
                    st.caption("还没有历史告警。先在控制台触发一次，再点“记录本次告警”。")
                else:
                    show = history.tail(50).copy()
                    cols = [
                        c
                        for c in [
                            "sample_id",
                            "alert_label",
                            "risk_score",
                            "predicted_label",
                            "source",
                            "evaluated_at",
                        ]
                        if c in show.columns
                    ]
                    st.dataframe(show[cols], use_container_width=True, hide_index=True, height=140)
                    st.download_button(
                        "下载完整告警日志",
                        data=alert_service.log_path.read_bytes(),
                        file_name=alert_service.log_path.name,
                        mime="text/csv",
                    )
            else:
                st.markdown(_event_table(engine.events), unsafe_allow_html=True)

'''

s = s[:i] + new + s[j:]
p.write_text(s, encoding="utf-8")
print("rewritten", len(s))
