# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Arm D's knowledge source: plain RAG over a Bedrock knowledge base, `--knowledge-base <ID>`.

On the synthetic benchmark this is the one managed knowledge base over the documents prefix that AWS Context
also connects to, so arm D and AWS Context search the same index. The agent calls `Retrieve` through one tool;
each call is counted as `bedrock-agent-runtime:Retrieve`.

What the knowledge base holds (its documents, their index status and the last sync) is read once, with
read-only `bedrock-agent` calls, for the run config and for the check that it holds exactly arm C's documents.
"""

from __future__ import annotations

import hashlib
import json
import threading
from urllib.parse import unquote, urlparse

RETRIEVE_API = "bedrock-agent-runtime:Retrieve"
NUMBER_OF_RESULTS = 5
# The documents bucket prefix the knowledge base's data source reads (infra/tallgrass_infra/names.py
# DOCUMENTS_PREFIX). Document paths are made relative to it, so they read like arm C's.
DOCUMENTS_PREFIX = "documents/"


def _s3_key(uri: str) -> str | None:
    """The object key of an s3:// URI or an HTTPS S3 URL, or None for anything else. A managed knowledge base's
    Retrieve gives sources as virtual-hosted HTTPS URLs (https://<bucket>.s3.<region>.amazonaws.com/<key>)."""
    if uri.startswith("s3://"):
        return uri[len("s3://"):].partition("/")[2]
    parsed = urlparse(uri)
    if parsed.scheme != "https" or not parsed.hostname or not parsed.hostname.endswith(".amazonaws.com"):
        return None
    host, path = parsed.hostname, unquote(parsed.path.lstrip("/"))
    if host.startswith("s3.") or host.startswith("s3-"):  # path style: s3.<region>.amazonaws.com/<bucket>/<key>
        return path.partition("/")[2]
    if ".s3." in host or ".s3-" in host:  # virtual-hosted style: <bucket>.s3.<region>.amazonaws.com/<key>
        return path
    return None


def relative_path(uri: str, prefix: str = DOCUMENTS_PREFIX) -> str:
    """s3://amzn-s3-demo-bucket/documents/tickets/TKT-1.md, or the same object as an HTTPS S3 URL, -> tickets/TKT-1.md.
    Anything else is returned as it is."""
    key = _s3_key(uri)
    if key is None:
        return uri
    return key[len(prefix):] if key.startswith(prefix) else key


class BedrockKnowledgeBase:
    def __init__(self, runtime_client, agent_client, knowledge_base_id: str, *,
                 number_of_results: int = NUMBER_OF_RESULTS) -> None:
        self.runtime, self.agent = runtime_client, agent_client
        self.knowledge_base_id = knowledge_base_id
        self.number_of_results = number_of_results
        self._contents: dict | None = None
        # retrieve() shares nothing but the thread-safe boto3 client; the contents are read once, under the lock,
        # though `run --concurrency` cells may ask at once (Q173).
        self._lock = threading.Lock()

    def retrieve(self, query: str) -> list[dict]:
        """The top passages for a query: [{"source": path, "score": ..., "text": ...}]. Raises botocore's
        ClientError on failure."""
        res = self.runtime.retrieve(
            knowledgeBaseId=self.knowledge_base_id, retrievalQuery={"text": query},
            retrievalConfiguration={"managedSearchConfiguration": {"numberOfResults": self.number_of_results}})
        out = []
        for r in res.get("retrievalResults", []):
            loc = r.get("location") or {}
            uri = ((loc.get("s3Location") or {}).get("uri") or (loc.get("customDocumentLocation") or {}).get("id")
                   or r.get("documentId") or "")
            out.append({"source": relative_path(uri), "score": r.get("score"),
                        "text": (r.get("content") or {}).get("text", "")})
        return out

    def _read_contents(self) -> dict:
        with self._lock:
            return self._read_contents_once()

    def _read_contents_once(self) -> dict:
        if self._contents is None:
            documents: dict[str, str] = {}
            syncs = []
            sources = self.agent.list_data_sources(knowledgeBaseId=self.knowledge_base_id)["dataSourceSummaries"]
            if not sources:
                raise SystemExit(f"--knowledge-base {self.knowledge_base_id}: it has no data source")
            for ds in sources:
                ids = {"knowledgeBaseId": self.knowledge_base_id, "dataSourceId": ds["dataSourceId"]}
                kwargs: dict = dict(ids)
                while True:
                    page = self.agent.list_knowledge_base_documents(**kwargs)
                    for d in page.get("documentDetails", []):
                        ident = d.get("identifier") or {}
                        uri = (ident.get("s3") or {}).get("uri") or (ident.get("custom") or {}).get("id", "")
                        documents[relative_path(uri)] = d["status"]
                    if not page.get("nextToken"):
                        break
                    kwargs["nextToken"] = page["nextToken"]
                jobs = self.agent.list_ingestion_jobs(
                    **ids, sortBy={"attribute": "STARTED_AT", "order": "DESCENDING"}, maxResults=1)
                for j in jobs.get("ingestionJobSummaries", []):
                    syncs.append({"data_source_id": ds["dataSourceId"], "ingestion_job_id": j["ingestionJobId"],
                                  "status": j["status"], "updated_at": str(j.get("updatedAt")),
                                  "statistics": j.get("statistics", {})})
            self._contents = {"documents": dict(sorted(documents.items())), "syncs": syncs,
                              "data_source_ids": [ds["dataSourceId"] for ds in sources]}
        return self._contents

    def describe(self) -> dict:
        """What the run config records about arm D's knowledge base. The hash covers the document paths and
        their index status, so a resume after a resync that changed them fails."""
        c = self._read_contents()
        return {
            "knowledge_base_id": self.knowledge_base_id,
            "data_source_ids": c["data_source_ids"],
            "number_of_results": self.number_of_results,
            "documents": list(c["documents"]),
            "not_indexed": [p for p, s in c["documents"].items() if s != "INDEXED"],
            "last_sync": c["syncs"][0] if len(c["syncs"]) == 1 else c["syncs"],
            "sha256": hashlib.sha256(json.dumps(c["documents"], sort_keys=True).encode()).hexdigest(),
        }

    def check_same_documents(self, documents) -> None:
        """Refuse a knowledge base that doesn't hold exactly arm C's documents (all of them, before any
        person-picked subset), every one indexed."""
        held = self._read_contents()["documents"]
        expected = set(documents.all_documents)
        problems = []
        if only_docs := sorted(expected - set(held)):
            problems.append(f"only in --documents: {', '.join(only_docs)}")
        if only_kb := sorted(set(held) - expected):
            problems.append(f"only in the knowledge base: {', '.join(only_kb)}")
        if not_indexed := sorted(p for p, s in held.items() if s != "INDEXED"):
            problems.append(f"not indexed: {', '.join(f'{p} ({held[p]})' for p in not_indexed)}")
        if problems:
            raise SystemExit(f"--knowledge-base {self.knowledge_base_id} must hold the same documents as "
                             f"--documents {documents.root}, so arms C and D see the same knowledge; "
                             + "; ".join(problems) + ". Sync the knowledge base (tallgrass-load sync-kb).")
