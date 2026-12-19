from sqlalchemy.orm import DeclarativeBase

class Base(DeclarativeBase):
    """SQLAlchemy declarative base shared by all ORM models.

    Example: ``class Ticket(Base): ...`` registers the ``tickets`` table in
    ``Base.metadata`` for Alembic migrations.
    """
    pass