"""FinScope database initialization script.

Creates all tables, seeds default risk templates, and creates a demo user/workspace.

Usage:
    cd backend
    python ../scripts/init_db.py

Or with Docker:
    docker compose exec backend python /app/scripts/init_db.py
"""

import asyncio
import json
import sys
import uuid
from pathlib import Path

# Support both the repository layout (backend/app) and the container layout
# (/app/app) without relying on the process working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT if (BACKEND_ROOT / "app").is_dir() else PROJECT_ROOT))

from passlib.context import CryptContext
from sqlalchemy import select, text

from app.database import async_session_factory, engine, init_db
from app.models import (  # noqa: F401 - ensure all models are registered
    Base,
    RiskTemplate,
    RiskTemplateItem,
    User,
    Workspace,
    WorkspaceMember,
)
from app.models.user import WorkspaceRole

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ---------------------------------------------------------------------------
# Default risk templates
# ---------------------------------------------------------------------------

DEFAULT_RISK_TEMPLATES = [
    {
        "name": "年报风险审查模板",
        "description": "针对上市公司年度报告的常见风险点检查",
        "category": "financial_report",
        "items": [
            {
                "risk_code": "FR-001",
                "name": "营业收入异常波动",
                "check_objective": "检查营业收入同比变动是否超过30%，分析原因是否合理",
                "evidence_type": "financial_data",
                "default_search_terms": json.dumps(["营业收入", "同比", "增长", "下降"], ensure_ascii=False),
                "deterministic_rules": json.dumps({"threshold_pct": 30}, ensure_ascii=False),
                "severity_rules": json.dumps({"high": ">50%", "medium": "30%-50%", "low": "<30%"}, ensure_ascii=False),
                "human_review_condition": "变动超过50%且无合理解释",
                "sort_order": 1,
            },
            {
                "risk_code": "FR-002",
                "name": "应收账款集中度风险",
                "check_objective": "检查应收账款占营收比例及前五大客户集中度",
                "evidence_type": "financial_data",
                "default_search_terms": json.dumps(["应收账款", "前五大客户", "集中度"], ensure_ascii=False),
                "deterministic_rules": json.dumps({"ar_to_revenue_threshold": 0.3}, ensure_ascii=False),
                "severity_rules": json.dumps({"high": ">50%", "medium": "30%-50%", "low": "<30%"}, ensure_ascii=False),
                "human_review_condition": "应收账款占营收超过50%",
                "sort_order": 2,
            },
            {
                "risk_code": "FR-003",
                "name": "毛利率异常变动",
                "check_objective": "检查毛利率同比变动是否超过5个百分点",
                "evidence_type": "financial_data",
                "default_search_terms": json.dumps(["毛利率", "同比", "变动"], ensure_ascii=False),
                "deterministic_rules": json.dumps({"threshold_pp": 5}, ensure_ascii=False),
                "severity_rules": json.dumps({"high": ">10pp", "medium": "5-10pp", "low": "<5pp"}, ensure_ascii=False),
                "human_review_condition": None,
                "sort_order": 3,
            },
            {
                "risk_code": "FR-004",
                "name": "关联交易披露完整性",
                "check_objective": "检查关联交易是否充分披露，定价是否公允",
                "evidence_type": "disclosure",
                "default_search_terms": json.dumps(["关联交易", "关联方", "定价公允"], ensure_ascii=False),
                "deterministic_rules": None,
                "severity_rules": json.dumps({"high": "未披露重大关联交易", "medium": "披露不完整"}, ensure_ascii=False),
                "human_review_condition": "存在未披露的关联方资金往来",
                "sort_order": 4,
            },
            {
                "risk_code": "FR-005",
                "name": "研发投入资本化比例",
                "check_objective": "检查研发费用资本化比例是否合理",
                "evidence_type": "financial_data",
                "default_search_terms": json.dumps(["研发费用", "资本化", "费用化"], ensure_ascii=False),
                "deterministic_rules": json.dumps({"capitalization_threshold": 0.5}, ensure_ascii=False),
                "severity_rules": json.dumps({"high": ">70%", "medium": "50%-70%"}, ensure_ascii=False),
                "human_review_condition": None,
                "sort_order": 5,
            },
        ],
    },
    {
        "name": "合规审查模板",
        "description": "针对金融合规文件的审查要点",
        "category": "regulation",
        "items": [
            {
                "risk_code": "REG-001",
                "name": "法规时效性检查",
                "check_objective": "检查引用的法规是否仍然有效（未被废止或修订）",
                "evidence_type": "regulation",
                "default_search_terms": json.dumps(["施行", "废止", "修订", "过渡期"], ensure_ascii=False),
                "deterministic_rules": None,
                "severity_rules": json.dumps({"high": "引用已废止法规", "medium": "引用即将到期法规"}, ensure_ascii=False),
                "human_review_condition": "法规状态不确定",
                "sort_order": 1,
            },
            {
                "risk_code": "REG-002",
                "name": "合规条件满足性",
                "check_objective": "检查是否满足法规规定的各项条件",
                "evidence_type": "regulation",
                "default_search_terms": json.dumps(["应当", "不得", "条件", "期限"], ensure_ascii=False),
                "deterministic_rules": None,
                "severity_rules": json.dumps({"high": "明确违反强制性规定", "medium": "部分条件未满足"}, ensure_ascii=False),
                "human_review_condition": "条件解释存在歧义",
                "sort_order": 2,
            },
        ],
    },
]

# ---------------------------------------------------------------------------
# Demo data
# ---------------------------------------------------------------------------

DEMO_USER = {
    "email": "demo@finscope.ai",
    "username": "demo",
    "password": "demo123",
    "full_name": "Demo User",
}

DEMO_WORKSPACE = {
    "name": "演示工作区",
    "description": "FinScope 演示用工作区，包含示例文档和风险模板",
}


async def seed_risk_templates(session) -> int:
    """Seed default risk templates. Returns count of templates created."""
    created = 0
    for tpl_data in DEFAULT_RISK_TEMPLATES:
        # Check if template already exists
        result = await session.execute(
            select(RiskTemplate).where(RiskTemplate.name == tpl_data["name"])
        )
        if result.scalar_one_or_none():
            print(f"  [skip] Template '{tpl_data['name']}' already exists")
            continue

        template = RiskTemplate(
            id=str(uuid.uuid4()),
            name=tpl_data["name"],
            description=tpl_data["description"],
            category=tpl_data["category"],
            is_active=True,
        )
        session.add(template)
        await session.flush()

        for item_data in tpl_data["items"]:
            item = RiskTemplateItem(
                id=str(uuid.uuid4()),
                template_id=template.id,
                **item_data,
            )
            session.add(item)

        created += 1
        print(f"  [ok] Created template '{tpl_data['name']}' with {len(tpl_data['items'])} items")

    await session.commit()
    return created


async def create_demo_user(session) -> User | None:
    """Create demo user if not exists. Returns the user or None if already exists."""
    result = await session.execute(select(User).where(User.email == DEMO_USER["email"]))
    existing = result.scalar_one_or_none()
    if existing:
        print(f"  [skip] Demo user '{DEMO_USER['email']}' already exists")
        return existing

    user = User(
        id=str(uuid.uuid4()),
        email=DEMO_USER["email"],
        username=DEMO_USER["username"],
        hashed_password=pwd_context.hash(DEMO_USER["password"]),
        full_name=DEMO_USER["full_name"],
        is_active=True,
    )
    session.add(user)
    await session.commit()
    print(f"  [ok] Created demo user: {DEMO_USER['email']} / {DEMO_USER['password']}")
    return user


async def create_demo_workspace(session, user: User) -> Workspace | None:
    """Create demo workspace if not exists. Returns the workspace or None."""
    result = await session.execute(
        select(Workspace).where(Workspace.name == DEMO_WORKSPACE["name"], Workspace.owner_id == user.id)
    )
    existing = result.scalar_one_or_none()
    if existing:
        print(f"  [skip] Demo workspace '{DEMO_WORKSPACE['name']}' already exists")
        return existing

    workspace = Workspace(
        id=str(uuid.uuid4()),
        name=DEMO_WORKSPACE["name"],
        description=DEMO_WORKSPACE["description"],
        owner_id=user.id,
    )
    session.add(workspace)
    await session.flush()

    membership = WorkspaceMember(
        id=str(uuid.uuid4()),
        workspace_id=workspace.id,
        user_id=user.id,
        role=WorkspaceRole.OWNER,
    )
    session.add(membership)
    await session.commit()
    print(f"  [ok] Created demo workspace: '{DEMO_WORKSPACE['name']}' (id={workspace.id})")
    return workspace


async def main():
    """Run full database initialization."""
    print("=" * 60)
    print("FinScope Database Initialization")
    print("=" * 60)

    # Step 1: Create all tables
    print("\n[1/4] Creating database tables...")
    await init_db()
    print("  [ok] All tables created (or already exist)")

    # Step 2: Seed risk templates
    print("\n[2/4] Seeding risk templates...")
    async with async_session_factory() as session:
        count = await seed_risk_templates(session)
        print(f"  Total new templates: {count}")

    # Step 3: Create demo user
    print("\n[3/4] Creating demo user...")
    async with async_session_factory() as session:
        user = await create_demo_user(session)

    # Step 4: Create demo workspace
    print("\n[4/4] Creating demo workspace...")
    if user:
        async with async_session_factory() as session:
            workspace = await create_demo_workspace(session, user)
            if workspace:
                print(f"\n  Workspace ID: {workspace.id}")
                print(f"  Use this ID when uploading documents or starting runs.")

    print("\n" + "=" * 60)
    print("Initialization complete!")
    print(f"\nDemo login credentials:")
    print(f"  Email:    {DEMO_USER['email']}")
    print(f"  Password: {DEMO_USER['password']}")
    print("=" * 60)

    # Dispose engine
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
