from pydantic.json_schema import GenerateJsonSchema


class FlatSchema(GenerateJsonSchema):
    """Resolves every $ref against the root $defs, then removes $defs."""

    def generate(self, schema, mode="validation"):
        doc = super().generate(schema, mode)

        def inline(node):
            if isinstance(node, dict):
                if "$ref" in node and isinstance(node["$ref"], str):
                    target = doc
                    for part in node["$ref"].removeprefix("#/").split("/"):
                        target = target[part]
                    merged = {
                        **target,
                        **{k: v for k, v in node.items() if k != "$ref"},
                    }
                    return inline(merged)
                return {k: inline(v) for k, v in node.items()}
            if isinstance(node, list):
                return [inline(x) for x in node]
            return node

        out = inline(doc)
        out.pop("$defs", None)
        return out
