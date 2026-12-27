
from pathlib import Path
from typing import TypedDict

import pytest

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.sqlite import SqliteSaver


# ====================================================
# 1. 定义 State
# ====================================================

class AgentState(TypedDict):
    query: str
    prepared: bool
    approved: bool
    answer: str
    prepare_count: int


def initial_state():
    return {
        "query": "计算 123 × 456",
        "prepared": False,
        "approved": False,
        "answer": "",
        "prepare_count": 0,
    }


def config_for(thread_id):
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


# ====================================================
# 2. 构建真实 LangGraph
# ====================================================

def build_test_graph(checkpointer):
    builder = StateGraph(AgentState)

    def prepare(state: AgentState):
        return {
            "prepared": True,
            "prepare_count": (
                state["prepare_count"] + 1
            ),
        }

    def approval(state: AgentState):
        decision = interrupt({
            "question": "是否批准任务？",
            "query": state["query"],
        })

        if type(decision) is not bool:
            raise ValueError("审批结果必须为 bool")

        if not decision:
            return {
                "approved": False,
                "answer": "审批未通过",
            }

        return {"approved": True}

    def aggregate(state: AgentState):
        return {
            "answer": "审批通过，123 × 456 = 56088"
        }

    def route(state: AgentState):
        return (
            "aggregate"
            if state["approved"]
            else END
        )

    builder.add_node("prepare", prepare)
    builder.add_node("approval", approval)
    builder.add_node("aggregate", aggregate)

    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "approval")

    builder.add_conditional_edges(
        "approval",
        route,
        {
            "aggregate": "aggregate",
            END: END,
        },
    )

    builder.add_edge("aggregate", END)

    return builder.compile(
        checkpointer=checkpointer
    )


# ====================================================
# 3. 安全恢复辅助函数
# ====================================================

def resume_if_waiting(graph, config, decision):
    snapshot = graph.get_state(config)

    pending = any(
        task.interrupts
        for task in snapshot.tasks
    )

    if not pending:
        raise ValueError("当前没有待审批的任务")

    return graph.invoke(
        Command(resume=decision),
        config=config,
    )


# ====================================================
# 4. 测试首次暂停是否保存检查点
# ====================================================

def test_interrupt_persists_state(tmp_path):
    db = tmp_path / "checkpoints.db"
    cfg = config_for("test-001")

    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:
        graph = build_test_graph(saver)

        result = graph.invoke(
            initial_state(),
            config=cfg,
        )

        snapshot = graph.get_state(cfg)

        assert "__interrupt__" in result
        assert snapshot.next == ("approval",)
        assert snapshot.values["prepared"] is True
        assert snapshot.values["prepare_count"] == 1

        assert any(
            task.interrupts
            for task in snapshot.tasks
        )

    assert db.exists()


# ====================================================
# 5. 测试关闭连接后恢复
# ====================================================

def test_resume_after_reopening_sqlite(tmp_path):
    db = tmp_path / "checkpoints.db"
    cfg = config_for("test-002")

    # 第一轮：执行到 Approval 并暂停
    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:
        graph = build_test_graph(saver)

        graph.invoke(
            initial_state(),
            config=cfg,
        )

        assert graph.get_state(cfg).next == (
            "approval",
        )

    # 原来的 Graph 和 SQLite 连接已经关闭
    # 第二轮：重新打开数据库、重新编译 Graph
    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:
        new_graph = build_test_graph(saver)

        before = new_graph.get_state(cfg)

        assert before.values["prepared"] is True
        assert before.next == ("approval",)

        resume_if_waiting(
            new_graph,
            cfg,
            decision=True,
        )

        after = new_graph.get_state(cfg)

        assert after.next == ()
        assert after.values["approved"] is True
        assert "56088" in after.values["answer"]


# ====================================================
# 6. 测试已完成节点不会重新执行
# ====================================================

def test_prepare_not_reexecuted(tmp_path):
    db = tmp_path / "checkpoints.db"
    cfg = config_for("test-003")

    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:
        graph = build_test_graph(saver)

        graph.invoke(
            initial_state(),
            config=cfg,
        )

        assert (
            graph.get_state(cfg)
            .values["prepare_count"]
        ) == 1

    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:
        graph = build_test_graph(saver)

        resume_if_waiting(
            graph,
            cfg,
            decision=True,
        )

        snapshot = graph.get_state(cfg)

        # 如果 prepare 重新执行，这个数字会变成 2
        assert snapshot.values["prepare_count"] == 1
        assert snapshot.next == ()


# ====================================================
# 7. 测试拒绝审批
# ====================================================

def test_reject_skips_aggregation(tmp_path):
    db = tmp_path / "checkpoints.db"
    cfg = config_for("test-004")

    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:
        graph = build_test_graph(saver)

        graph.invoke(
            initial_state(),
            config=cfg,
        )

        resume_if_waiting(
            graph,
            cfg,
            decision=False,
        )

        snapshot = graph.get_state(cfg)

        assert snapshot.next == ()
        assert snapshot.values["approved"] is False
        assert snapshot.values["answer"] == (
            "审批未通过"
        )


# ====================================================
# 8. 测试重复审批被业务逻辑阻止
# ====================================================

def test_duplicate_resume_rejected(tmp_path):
    db = tmp_path / "checkpoints.db"
    cfg = config_for("test-005")

    with SqliteSaver.from_conn_string(
        str(db)
    ) as saver:
        graph = build_test_graph(saver)

        graph.invoke(
            initial_state(),
            config=cfg,
        )

        resume_if_waiting(
            graph,
            cfg,
            decision=True,
        )

        first = graph.get_state(cfg)

        assert first.next == ()

        # 已完成的工作流不允许再次审批
        with pytest.raises(
            ValueError,
            match="没有待审批"
        ):
            resume_if_waiting(
                graph,
                cfg,
                decision=True,
            )

        second = graph.get_state(cfg)

        assert second.values == first.values
        assert second.next == ()
