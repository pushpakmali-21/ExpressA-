# FastAPI Routing

FastAPI provides a powerful and intuitive routing system to handle HTTP requests.

## Path Parameters

You can declare path parameters or variables with the same syntax used by Python format strings:

```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/items/{item_id}")
async def read_item(item_id: int):
    return {"item_id": item_id}
```

The value of the path parameter `item_id` will be passed to your function as the argument `item_id`.
By declaring the type of the path parameter (e.g. `int`), FastAPI gives you data validation and automatic conversion.

## Query Parameters

When you declare other function parameters that are not part of the path parameters, they are automatically interpreted as "query" parameters.

```python
from fastapi import FastAPI

app = FastAPI()

fake_items_db = [{"item_name": "Foo"}, {"item_name": "Bar"}, {"item_name": "Baz"}]

@app.get("/items/")
async def read_item(skip: int = 0, limit: int = 10):
    return fake_items_db[skip : skip + limit]
```

The query is the set of key-value pairs that go after the `?` in a URL, separated by `&` characters.
For example, in the URL:
`http://127.0.0.1:8000/items/?skip=0&limit=10`
