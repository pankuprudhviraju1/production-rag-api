import { useState, useRef, useEffect, type ReactNode } from "react";
import {
  BookOpenText,
  Check,
  ChevronRight,
  Copy,
  FileText,
  ThumbsUp,
  ThumbsDown,
  X,
} from "lucide-react";
import { api, modes, type Doc, type Result, type Passage } from "./api";

export function Modal({
  title,
  children,
  close,
  wide = false,
}: {
  title: string;
  children: ReactNode;
  close?: () => void;
  wide?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog
      ref={ref}
      className={wide ? "wide" : ""}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault();
        close?.();
      }}
      onClick={(e) => {
        if (e.target === ref.current) close?.();
      }}
    >
      <div className="modalBody">
        <div className="row">
          <h2>{title}</h2>
          {close && (
            <button className="icon" aria-label="Close" onClick={close}>
              <X />
            </button>
          )}
        </div>
        {children}
      </div>
    </dialog>
  );
}

function context(hit: Passage) {
  const text = hit.text.replace(/\s+/g, " ");
  const start = hit.quote ? text.indexOf(hit.quote) : -1;
  if (start < 0 || !hit.quote) return text;
  return (
    <>
      {text.slice(0, start)}
      <mark>{hit.quote}</mark>
      {text.slice(start + hit.quote.length)}
    </>
  );
}

function ScanPreview({ file, page }: { file: File; page: number }) {
  const container = useRef<HTMLDivElement>(null);
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    const target = container.current;
    if (!expanded || !target) return;
    let active = true;
    target.textContent = "Opening original…";
    import("./ocr")
      .then(({ preview }) => preview(file, page))
      .then((canvas) => {
        if (!active) return;
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", file.name + ", page " + page);
        target.replaceChildren(canvas);
      })
      .catch(() => {
        if (active)
          target.textContent = "Reopen the original file to check this page.";
      });
    return () => {
      active = false;
      target.replaceChildren();
    };
  }, [file, page, expanded]);
  return (
    <details
      className="scanPreview"
      onToggle={(e) => setExpanded(e.currentTarget.open)}
    >
      <summary>View original scan</summary>
      <div ref={container} />
    </details>
  );
}

export function Answer({
  result,
  docs,
  onError,
}: {
  result: Result;
  docs: Doc[];
  onError: (e: unknown) => void;
}) {
  const [source, setSource] = useState<Passage>();
  const [trace, setTrace] = useState(false);
  const [copied, setCopied] = useState(false);
  const [vote, setVote] = useState<boolean>();
  const sourceDoc = docs.find((doc) => doc.id === source?.document_id);
  const t = result.trace;
  async function copy() {
    try {
      await navigator.clipboard.writeText(
        [
          result.answer,
          ...result.citations.map((c) => c.filename + ", p. " + c.page),
        ].join("\n"),
      );
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      onError(new Error("Clipboard access is unavailable."));
    }
  }
  async function feedback(helpful: boolean) {
    try {
      await api("feedback", "POST", { id: t.id, helpful });
      setVote(helpful);
    } catch (e) {
      onError(e);
    }
  }
  return (
    <div className="answer">
      <div className="answerName">
        <img width="24" alt="" src="/folio.svg" />
        Folio
      </div>
      <p>{result.answer}</p>
      {result.citations.map((hit) => (
        <button
          className="source"
          key={hit.id + String(hit.quote)}
          onClick={() => setSource(hit)}
        >
          <FileText size={16} />
          <span>{hit.filename}</span> · p. {hit.page}
          <ChevronRight size={15} />
        </button>
      ))}
      {t.fallback && (
        <p className="small">
          The configured model was unavailable. The local reader handled this
          question.
        </p>
      )}
      <div className="answerActions">
        <button onClick={() => setTrace(true)}>
          <BookOpenText size={16} />
          View retrieval
          <ChevronRight size={14} />
        </button>
        <span>{t.cached ? "Cached" : Math.round(t.latency_ms) + " ms"}</span>
        <div className="grow" />
        <button title="Copy answer" aria-label="Copy answer" onClick={copy}>
          {copied ? <Check /> : <Copy />}
        </button>
        <button
          aria-pressed={vote === true}
          aria-label="Helpful"
          title="Helpful"
          onClick={() => feedback(true)}
        >
          <ThumbsUp />
        </button>
        <button
          aria-pressed={vote === false}
          aria-label="Unhelpful"
          title="Unhelpful"
          onClick={() => feedback(false)}
        >
          <ThumbsDown />
        </button>
      </div>
      {source && (
        <Modal wide title="Cited passage" close={() => setSource(undefined)}>
          <p className="small">
            <strong>{source.filename}</strong> · Page {source.page}
          </p>
          <div className="context">{context(source)}</div>
          {sourceDoc?.ocr_pages?.includes(source.page) && (
            <>
              <p className="small">
                Read with OCR. Check important details against the original
                scan.
              </p>
              {sourceDoc.original && (
                <ScanPreview file={sourceDoc.original} page={source.page} />
              )}
            </>
          )}
        </Modal>
      )}
      {trace && (
        <Modal wide title="Retrieval details" close={() => setTrace(false)}>
          <p>
            {t.mode === "field" ? "Exact field" : modes[t.mode]} · {t.engine}
            {t.cached ? " · Cached" : ""}
          </p>
          <p className="small">
            Retrieval {t.retrieval_ms} ms · Answer {t.answer_ms} ms · API cost{" "}
            {t.cost_usd === null ? "unknown" : "$" + t.cost_usd.toFixed(6)}
          </p>
          {t.prompt && (
            <details>
              <summary>
                Model instructions · {t.input_tokens ?? "?"} input /{" "}
                {t.output_tokens ?? "?"} output tokens
              </summary>
              <p>{t.prompt}</p>
            </details>
          )}
          <h3>Retrieved passages ({result.passages.length})</h3>
          {result.passages.map((hit, i) => (
            <details className="passage" key={hit.id} open={i === 0}>
              <summary>
                {i + 1}. {hit.filename} · Page {hit.page}
              </summary>
              <div className="small">
                {hit.score === null
                  ? "Exact value from the selected document"
                  : "Cosine " + hit.score.toFixed(3)}
                {hit.bm25 != null && " · BM25 " + hit.bm25.toFixed(2)}
                {hit.rrf != null && " · RRF " + hit.rrf.toFixed(5)}
                {hit.rerank != null && " · Logit " + hit.rerank.toFixed(2)}
              </div>
              <div className="context">
                {context(result.citations.find((c) => c.id === hit.id) ?? hit)}
              </div>
            </details>
          ))}
        </Modal>
      )}
    </div>
  );
}
