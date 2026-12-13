from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.config import settings

engine = create_engine(
    settings.sqlalchemy_database_url,
    echo=settings.debug,
    # Hosted Postgres (Neon) suspends idle databases and drops stale sockets;
    # pre-ping checks the connection before handing it to a request.
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)