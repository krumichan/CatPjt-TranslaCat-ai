from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi


# 済みの OpenAPI 仕様があれば再利用し、初回はアプリのルートにサーバー間認証の記載を追加する。
def set_custom_openapi(app: FastAPI):
    if app.openapi_schema:
        return app.openapi_schema

    # 現在のルートを基に仕様を作る。認証の説明を付ける前に FastAPI 標準の生成を完了させる。
    openapi_schema = get_openapi(
        title=app.title,
        version="1.0.0",
        description="Project Cat AI Server API 명세서 - 서버 간 통신 보안 적용됨",
        routes=app.routes,
    )

    # ドキュメントが参照する API キー方式を登録してから、仕様全体の既定の認証要件に設定する。
    openapi_schema["components"]["securitySchemes"] = {
        "ApiKeyAuth": {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-KEY",
            "description": "서버 간 통신용 API 키를 입력하세요.",
        }
    }
    openapi_schema["security"] = [{"ApiKeyAuth": []}]

    # 組み立てが終わった仕様だけを cache し、後の仕様取得も同じ内容を返す。
    app.openapi_schema = openapi_schema
    return app.openapi_schema
