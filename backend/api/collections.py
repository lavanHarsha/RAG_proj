from uuid import uuid4

from fastapi import APIRouter, Request, Response

from .auth import CurrentSession
from .schemas import CollectionCreate, CollectionResponse

router = APIRouter(prefix="/collections", tags=["collections"])


@router.post("", status_code=201)
def create_collection(
    payload: CollectionCreate, request: Request, session: CurrentSession
) -> CollectionResponse:
    with request.app.state.database.connect() as connection:
        row = connection.execute(
            """INSERT INTO collections (id, user_id, name) VALUES (?, ?, ?)
               RETURNING id, name, created_at""",
            (str(uuid4()), session.id, payload.name),
        ).fetchone()
    return CollectionResponse(**dict(row))


@router.get("")
def list_collections(request: Request, session: CurrentSession) -> list[CollectionResponse]:
    with request.app.state.database.connect() as connection:
        rows = connection.execute(
            """SELECT id, name, created_at FROM collections
               WHERE user_id = ? ORDER BY created_at, id""",
            (session.id,),
        ).fetchall()
    return [CollectionResponse(**dict(row)) for row in rows]


@router.delete("/{collection_id}", status_code=204)
def delete_collection(collection_id: str, request: Request, session: CurrentSession) -> Response:
    request.app.state.documents.delete_collection(session.id, collection_id)
    request.app.state.extraction.wake.set()
    return Response(status_code=204)
