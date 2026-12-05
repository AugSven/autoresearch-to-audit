"""Local MCP stdio transport. JSON-RPC messages occupy one line each."""
import json
import sys

from .service import Workspace

TOOLS = {
    "audit_review": ("Review ordered text turns using a registered policy and model.",
                     "review", {"messages": "array", "policy_id": "string", "model_id": "string"}),
    "audit_generate": ("Generate an audit case library from registered templates.",
                       "generate", {"policy_id": "string", "template_id": "string",
                                    "seed": "integer", "max_cases": "integer"}),
    "audit_evaluate": ("Evaluate a candidate against a baseline on the development split.",
                       "evaluate", {"library_id": "string", "baseline_id": "string",
                                    "candidate_id": "string", "limits_id": "string"}),
    "audit_export_sft": ("Export approved training cases in SFT format.",
                         "export", {"library_id": "string"}),
    "audit_train": ("Start a bounded local CPU or LoRA training job.",
                    "start", {"dataset_id": "string", "backend": "string",
                              "budget_seconds": "integer", "seed": "integer"}),
    "audit_status": ("Get a local training job status and candidate ID.",
                     "status", {"task_id": "string"}),
}


def tool_list():
    return [{"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": {key: {"type": kind, **(
            {"items": {"type": "string"}} if kind == "array" else {})}
            for key, kind in params.items()},
        "required": list(params), "additionalProperties": False,
    }} for name, (description, _, params) in TOOLS.items()]


def response(request, workspace):
    method = request.get("method")
    if "id" not in request:
        return None
    envelope = {"jsonrpc": "2.0", "id": request["id"]}
    params = request.get("params", {})
    try:
        if method == "initialize":
            version = params.get("protocolVersion")
            result = {"protocolVersion": version if version in
                      ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25") else "2025-06-18",
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "auditresearch", "version": "0.2.3"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": tool_list()}
        elif method == "tools/call":
            _, operation, signature = TOOLS[params["name"]]
            arguments = params.get("arguments", {})
            try:
                types = {"array": list, "string": str, "integer": int}
                if (not isinstance(arguments, dict) or arguments.keys() != signature.keys()
                        or any(type(arguments[key]) is not types[kind]
                               for key, kind in signature.items())):
                    raise ValueError("arguments do not match the tool schema")
                value = getattr(workspace, operation)(**arguments)
                result = {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}]}
            except (ValueError, KeyError, TypeError, OSError) as error:
                message = str(error) if isinstance(error, ValueError) else "invalid or unavailable resource"
                result = {"isError": True, "content": [{"type": "text", "text": message}]}
        else:
            return {**envelope, "error": {"code": -32601, "message": "Method not found"}}
    except (KeyError, TypeError, AttributeError):
        return {**envelope, "error": {"code": -32602, "message": "Invalid params"}}
    return {**envelope, "result": result}


def serve():
    workspace = Workspace()
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line)
        except (ValueError, UnicodeError):
            output = {"jsonrpc": "2.0", "id": None,
                      "error": {"code": -32700, "message": "Parse error"}}
        else:
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or not request.get("method"):
                output = {"jsonrpc": "2.0", "id": None,
                          "error": {"code": -32600, "message": "Invalid request"}}
            else:
                output = response(request, workspace)
        if output is not None:
            print(json.dumps(output), flush=True)


if __name__ == "__main__":
    serve()
