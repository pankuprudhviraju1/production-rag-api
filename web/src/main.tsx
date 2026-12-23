import { useState, useEffect, useRef, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  Plus,
  MessageSquare,
  LibraryBig,
  ChartNoAxesCombined,
  CodeXml,
  ArrowUpRight,
  ArrowUp,
  FileText,
  ImageIcon,
  ScanText,
  FolderOpen,
  PanelLeft,
  ChevronDown,
  UploadCloud,
  LoaderCircle,
  Plane,
  Laptop,
  CalendarDays,
  X,
  Settings2,
  Trash2,
  SlidersHorizontal,
  Check,
  BookOpen,
  KeyRound,
  Paperclip,
} from "lucide-react";
import "@fontsource-variable/dm-sans";
import "@fontsource-variable/newsreader";
import {
  api,
  ask,
  ApiError,
  setKey,
  modes,
  type Mode,
  type Doc,
  type Result,
  type Config,
} from "./api";
import { Modal, Answer } from "./Evidence";
import { Analytics } from "./Analytics";
import "./style.css";

const demoNotice =
  "The demo processes document text and questions. Avoid sensitive files. Refreshing clears your uploads.";
const suggestions = [
  [Plane, "What is the daily meal allowance for travel?"],
  [Laptop, "How much can I spend on home office equipment?"],
  [CalendarDays, "How many paid vacation days do I get?"],
] as const;

function FileIcon({ doc }: { doc: Doc }) {
  const Icon = !/\.pdf$/i.test(doc.filename)
    ? ImageIcon
    : doc.ocr_pages?.length
      ? ScanText
      : FileText;
  return (
    <span className={"pdf" + (Icon === FileText ? "" : " scanned")}>
      <Icon size={18} />
    </span>
  );
}

type Turn = { question: string; result?: Result };
type Chat = { id: string; turns: Turn[]; scope: string };
type Page = "Chat" | "Library" | "Analytics";
const pages = {
  Chat: MessageSquare,
  Library: LibraryBig,
  Analytics: ChartNoAxesCombined,
} as const;

function Menu({
  label,
  icon,
  options,
  value,
  change,
}: {
  label: string;
  icon: ReactNode;
  options: { id: string; name: string; detail?: string }[];
  value: string;
  change: (id: string) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [open, toggle] = useState(false);
  useEffect(() => {
    if (!open) return;
    function outside(e: Event) {
      if (!ref.current?.contains(e.target as Node)) toggle(false);
    }
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [open]);
  return (
    <div
      className="menu"
      ref={ref}
      onKeyDown={(e) => {
        if (e.key === "Escape") toggle(false);
      }}
    >
      <button
        className="select"
        aria-label={label}
        title={label}
        aria-expanded={open}
        onClick={() => toggle(!open)}
      >
        {icon}
        <span>{options.find((o) => o.id === value)?.name}</span>
        <ChevronDown size={14} />
      </button>
      {open && (
        <div className="popover">
          <strong>{label}</strong>
          {options.map((o) => (
            <button
              key={o.id}
              onClick={() => {
                change(o.id);
                toggle(false);
              }}
            >
              <div>
                {o.name}
                {o.detail && <small>{o.detail}</small>}
              </div>
              {value === o.id && <Check size={16} />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function App() {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [config, setConfig] = useState<Config>();
  const [page, setPage] = useState<Page>("Chat");
  const [mode, setMode] = useState<Mode>("rerank");
  const [scope, setScope] = useState("");
  const [question, setQuestion] = useState("");
  const [chats, setChats] = useState<Chat[]>([]);
  const [active, setActive] = useState("");
  const [pending, setPending] = useState(false);
  const [draft, setDraft] = useState("");
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState("");
  const scanController = useRef<AbortController | null>(null);
  const [error, setError] = useState("");
  const [remove, setRemove] = useState<Doc>();
  const [locked, setLocked] = useState(false);
  const [settings, setSettings] = useState(false);
  const [weight, setWeight] = useState(50);
  const [count, setCount] = useState(5);
  const [collapsed, setCollapsed] = useState(false);
  const [mobile, setMobile] = useState(false);
  const upload = useRef<HTMLInputElement>(null);
  const chatSequence = useRef(0);
  const input = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const current = chats.find((c) => c.id === active);
  const demo = config?.demo === true;
  const busy = pending || uploading || !config;
  const uploads = docs.filter((doc) => doc.id !== config?.sample_id);
  const sample = docs.find((d) => d.id === config?.sample_id);
  const showSample = sample && (!scope || scope === sample.id);
  function fail(e: unknown) {
    if (e instanceof ApiError && e.status === 401) setLocked(true);
    setError(
      e instanceof Error
        ? e.message
        : "Something went wrong. Please try again.",
    );
  }
  async function load() {
    try {
      const cfg = await api<Config>("config");
      const items = await api<Doc[]>("documents");
      setDocs(items);
      setConfig(cfg);
      setLocked(false);
      setError("");
    } catch (e) {
      fail(e);
    }
  }
  useEffect(() => {
    void load();
  }, []);
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [current?.turns.length, active, pending, page]);
  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if (e.key === "Escape") setMobile(false);
      if (
        !document.querySelector("dialog[open]") &&
        (e.metaKey || e.ctrlKey) &&
        e.key.toLowerCase() === "k"
      ) {
        e.preventDefault();
        newChat();
      }
    }
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, []);
  function go(next: Page) {
    setPage(next);
    setMobile(false);
  }
  function newChat(doc = "") {
    setActive("");
    setQuestion("");
    setScope(doc);
    setError("");
    go("Chat");
    requestAnimationFrame(() => input.current?.focus());
  }
  async function add(file?: File) {
    if (busy) return;
    setError("");
    setUploading(true);
    const controller = new AbortController();
    scanController.current = controller;
    setMobile(false);
    try {
      if (demo && file && uploads.length >= 3)
        throw new Error(
          "This demo supports three uploads. Remove a document from the library to add another.",
        );
      let item: Doc;
      if (!file) {
        item = await api<Doc>("sample", "POST");
      } else {
        if (file.size > 10 * 1024 * 1024)
          throw new Error("Choose a file up to 10 MiB.");
        setProgress("Checking document…");
        const { scan } = await import("./ocr");
        const source = await scan(file, setProgress, controller.signal);
        controller.signal.throwIfAborted();
        scanController.current = null;
        setProgress("Indexing document…");
        if (source) {
          item = await api<Doc>("documents/ocr", "POST", source);
          item.original = file;
        } else {
          if (demo && file.size > 3 * 1024 * 1024)
            throw new Error("Choose a text PDF up to 3 MiB.");
          const form = new FormData();
          form.append("file", file);
          item = await api<Doc>("documents", "POST", form);
        }
      }
      if (demo && item.chunks > 64)
        throw new Error(
          "The demo supports 64 passages per document. Try a shorter document.",
        );
      if (demo && item.id !== config?.sample_id && !item.bundle)
        throw new Error(
          "The document index is unavailable. Try uploading again.",
        );
      setDocs((prev) =>
        prev.some((d) => d.id === item.id)
          ? prev.map((d) => (d.id === item.id ? item : d))
          : [...prev, item],
      );
      newChat(item.id);
    } catch (e) {
      if (!controller.signal.aborted) fail(e);
    } finally {
      scanController.current = null;
      setProgress("");
      setUploading(false);
    }
  }
  async function deleteDoc(doc: Doc) {
    setRemove(undefined);
    try {
      if (!demo) await api("documents/" + doc.id, "DELETE");
      setDocs((prev) => prev.filter((d) => d.id !== doc.id));
      setChats((prev) =>
        prev.filter(
          (c) =>
            c.scope !== doc.id &&
            !c.turns.some((t) =>
              t.result?.passages.some((p) => p.document_id === doc.id),
            ),
        ),
      );
      if (scope === doc.id) setScope("");
    } catch (e) {
      fail(e);
    }
  }
  async function submit(prompt = question) {
    const q = prompt.trim();
    if (!q || busy || docs.length === 0) return;
    const id = current?.id ?? String(++chatSequence.current);
    const turns = current?.turns ?? [];
    const chat = { id, scope, turns: [...turns, { question: q }] };
    setChats((prev) => [chat, ...prev.filter((c) => c.id !== id)].slice(0, 20));
    setActive(id);
    setPending(true);
    setQuestion("");
    setError("");
    setDraft("");
    try {
      const result = await ask(
        {
          question: q,
          document_id: scope || null,
          mode,
          k: count,
          keyword_weight: weight / 100,
          // In the hosted demo only the selected document indexes travel with a question.
          ...(demo && {
            include_sample: Boolean(showSample),
            uploads: uploads
              .filter((doc) => !scope || scope === doc.id)
              .map((doc) => doc.bundle),
          }),
        },
        setDraft,
      );
      setChats((prev) =>
        prev.map((c) =>
          c.id === id
            ? { ...c, turns: [...turns, { question: q, result }] }
            : c,
        ),
      );
    } catch (e) {
      fail(e);
      setQuestion(q);
      setChats((prev) =>
        prev.flatMap((c) =>
          c.id !== id ? [c] : turns.length ? [{ ...c, turns }] : [],
        ),
      );
    } finally {
      setPending(false);
      setDraft("");
      input.current?.focus();
    }
  }
  function choose() {
    upload.current?.click();
  }
  function toggle() {
    if (matchMedia("(max-width: 780px)").matches) setMobile((v) => !v);
    else setCollapsed((v) => !v);
  }
  const uploadButton = (
    <button className="upload" onClick={choose} disabled={busy}>
      {uploading ? <LoaderCircle className="spin" /> : <UploadCloud />}
      {uploading ? "Processing…" : "Upload PDF or image"}
    </button>
  );
  const composer = (
    <div className="composer">
      <textarea
        ref={input}
        aria-label="Question"
        maxLength={500}
        placeholder={
          !config
            ? "Connecting to your workspace…"
            : docs.length
              ? "Ask a question about your documents…"
              : "Upload a PDF or image to get started…"
        }
        value={question}
        disabled={!docs.length}
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            void submit();
          }
        }}
      />
      <div className="controls">
        <button
          className="icon attach"
          aria-label="Attach PDF or image"
          onClick={choose}
          disabled={busy}
        >
          <Paperclip />
        </button>
        <div className="rule" />
        <Menu
          label="Search in"
          icon={<FolderOpen size={16} />}
          options={[
            { id: "", name: "All documents" },
            ...docs.map((d) => ({ id: d.id, name: d.filename })),
          ]}
          value={scope}
          change={setScope}
        />
        <Menu
          label="Search method"
          icon={<SlidersHorizontal size={15} />}
          options={[
            {
              id: "rerank",
              name: modes.rerank,
              detail: "Rescore the best matches with MiniLM",
            },
            {
              id: "hybrid",
              name: modes.hybrid,
              detail: "Combine keyword and vector search",
            },
            {
              id: "vector",
              name: modes.vector,
              detail: "Match by semantic similarity",
            },
          ]}
          value={mode}
          change={(id) => setMode(id as Mode)}
        />
        <div className="grow" />
        <button
          className="send"
          aria-label="Send question"
          disabled={busy || !question.trim() || !docs.length}
          onClick={() => submit()}
        >
          {pending ? <LoaderCircle className="spin" /> : <ArrowUp />}
        </button>
      </div>
    </div>
  );
  return (
    <div
      className={
        "workspace" +
        (collapsed ? " collapsed" : "") +
        (mobile ? " mobileOpen" : "")
      }
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        const f = e.dataTransfer.files[0];
        if (f && !locked && !document.querySelector("dialog[open]"))
          void add(f);
      }}
    >
      <input
        ref={upload}
        type="file"
        accept=".pdf,.jpg,.jpeg,.png,.webp,.bmp,.avif,application/pdf,image/jpeg,image/png,image/webp,image/bmp,image/avif"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) void add(f);
        }}
      />
      {mobile && (
        <button
          className="scrim"
          aria-label="Close sidebar"
          onClick={() => setMobile(false)}
        />
      )}
      <aside>
        <div className="brand">
          <img src="/folio.svg" alt="" />
          Folio
          <button
            className="icon"
            aria-label="Collapse sidebar"
            onClick={toggle}
          >
            <PanelLeft />
          </button>
        </div>
        <button className="primary newChat" onClick={() => newChat()}>
          <Plus size={19} />
          New chat<kbd>⌘ K</kbd>
        </button>
        <div className="sideSection">
          <div className="eyebrow">
            Documents<span>{docs.length}</span>
          </div>
          {uploadButton}
          {demo && <p className="uploadNote">{demoNotice}</p>}
          <div className="documentList">
            {docs.map((doc) => (
              <button
                key={doc.id}
                className={"file" + (scope === doc.id ? " selected" : "")}
                title={"Ask about " + doc.filename}
                onClick={() => newChat(doc.id)}
              >
                <FileIcon doc={doc} />
                <div>
                  {doc.filename}
                  <small>
                    {doc.pages} {doc.pages === 1 ? "page" : "pages"}
                    {doc.id === sample?.id
                      ? " · Sample"
                      : doc.ocr_pages?.length
                        ? " · OCR"
                        : ""}
                  </small>
                </div>
              </button>
            ))}
          </div>
        </div>
        <div className="sideSection recent">
          <div className="eyebrow">Recent chats</div>
          {!chats.length && <p>Your chats will appear here.</p>}
          {chats.map((c) => (
            <button
              key={c.id}
              className={c.id === active ? "selected" : ""}
              onClick={() => {
                setActive(c.id);
                setScope(c.scope);
                go("Chat");
                setQuestion("");
              }}
            >
              <MessageSquare size={15} />
              <span>{c.turns[0].question}</span>
            </button>
          ))}
        </div>
        <div className="status">
          <span className={config ? "online" : ""} />
          {!config
            ? "Connecting…"
            : demo
              ? "Live demo"
              : config.model
                ? "Connected model"
                : "Local models"}
          <button
            className="icon"
            aria-label="Settings"
            onClick={() => setSettings(true)}
          >
            <Settings2 />
          </button>
        </div>
      </aside>
      <main>
        <header>
          <button
            className="icon expand"
            onClick={toggle}
            aria-label="Open sidebar"
          >
            <PanelLeft />
          </button>
          <nav>
            {(Object.keys(pages) as Page[]).map((p) => {
              const Icon = pages[p];
              return (
                <button
                  key={p}
                  onClick={() => go(p)}
                  aria-current={p === page ? "page" : undefined}
                >
                  <Icon size={17} />
                  {p}
                </button>
              );
            })}
          </nav>
          <a href="/docs" target="_blank" rel="noreferrer" className="docs">
            <CodeXml size={17} /> API docs <ArrowUpRight size={14} />
          </a>
        </header>
        {progress && (
          <div role="status" className="alert progress">
            <LoaderCircle size={18} className="spin" />
            <span>{progress}</span>
            {scanController.current && (
              <button onClick={() => scanController.current?.abort()}>
                Cancel
              </button>
            )}
          </div>
        )}
        {error && !locked && (
          <div role="alert" className="alert">
            {error}
            {!config && <button onClick={load}>Retry</button>}
            <button aria-label="Dismiss" onClick={() => setError("")}>
              <X size={16} />
            </button>
          </div>
        )}
        {page === "Chat" &&
          (!current ? (
            <div className="home">
              <div className="welcome">
                <img className="landscape" alt="" src="/landscape.svg" />
                <h1>Ask your documents</h1>
                <p>
                  {!config
                    ? error
                      ? "Unable to connect to your workspace."
                      : "Preparing the document library…"
                    : docs.length
                      ? "Get answers backed by quotes and page citations."
                      : "Upload a PDF or image, or try the sample handbook."}
                </p>
                {composer}
                {showSample ? (
                  <div className="examples">
                    <div className="try">
                      Try asking about the sample handbook
                    </div>
                    <div className="suggestions">
                      {suggestions.map(([Icon, q]) => (
                        <button
                          key={q}
                          onClick={() => submit(q)}
                          disabled={busy}
                        >
                          <div>
                            <Icon size={19} />
                            <ArrowUpRight size={16} />
                          </div>
                          {q}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : !config ? (
                  !error && (
                    <div className="start" role="status">
                      <LoaderCircle size={18} className="spin" />
                      Starting Folio…
                    </div>
                  )
                ) : (
                  !docs.length && (
                    <div className="start">
                      {uploadButton}
                      <button
                        className="secondary"
                        onClick={() => add()}
                        disabled={busy}
                      >
                        <BookOpen size={17} />
                        Try sample PDF
                      </button>
                    </div>
                  )
                )}
              </div>
            </div>
          ) : (
            <section className="chat">
              <div className="messages">
                <div className="thread">
                  {current.turns.map((turn, i) => (
                    <div className="turn" key={i}>
                      <div className="question">{turn.question}</div>
                      {turn.result ? (
                        <Answer
                          result={turn.result}
                          docs={docs}
                          onError={fail}
                        />
                      ) : (
                        <div className="waiting">
                          <LoaderCircle size={18} className="spin" />
                          {draft || "Searching documents…"}
                        </div>
                      )}
                    </div>
                  ))}
                  <div ref={bottom} />
                </div>
              </div>
              <div className="dock">
                {composer}
                <small>Check the cited passage for context.</small>
              </div>
            </section>
          ))}
        {page === "Library" && (
          <section className="subpage">
            <div className="pageHeading">
              <h1>Library</h1>
              {uploadButton}
            </div>
            <p>
              {demo
                ? "Up to three uploads with 64 indexed passages each. Text PDFs up to 3 MiB, scanned PDFs and images up to 10 MiB."
                : "PDFs and images up to 10 MiB and 100 pages."}{" "}
              Scans and images use English OCR in your browser. Choose a PDF,
              PNG, JPEG, WebP, BMP or AVIF.
            </p>
            {demo && <p className="small">{demoNotice}</p>}
            {config?.model && (
              <p>
                Questions and retrieved passages may be sent to {config.model}.
              </p>
            )}
            <div className="library">
              {docs.map((doc) => (
                <div key={doc.id}>
                  <button onClick={() => newChat(doc.id)}>
                    <FileIcon doc={doc} />
                    <div>
                      {doc.filename}
                      <small>
                        {doc.pages} {doc.pages === 1 ? "page" : "pages"} ·{" "}
                        {doc.chunks}{" "}
                        {doc.chunks === 1
                          ? "indexed passage"
                          : "indexed passages"}
                        {doc.id === sample?.id
                          ? " · Sample"
                          : doc.ocr_pages?.length
                            ? " · OCR"
                            : ""}
                      </small>
                    </div>
                  </button>
                  <button
                    className="icon"
                    aria-label={"Remove " + doc.filename}
                    disabled={busy}
                    onClick={() => setRemove(doc)}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </div>
            {!sample && (
              <button
                className="secondary"
                disabled={busy}
                onClick={() => add()}
              >
                <BookOpen size={16} />
                Load sample handbook
              </button>
            )}
          </section>
        )}
        {page === "Analytics" && <Analytics onError={fail} />}
      </main>
      {remove && (
        <Modal title="Remove document?" close={() => setRemove(undefined)}>
          <p>
            Remove {remove.filename} and its indexed passages from this library?
            Chats using these passages will also be cleared.
          </p>
          <div className="actions">
            <button className="secondary" onClick={() => setRemove(undefined)}>
              Cancel
            </button>
            <button className="danger" onClick={() => deleteDoc(remove)}>
              Remove
            </button>
          </div>
        </Modal>
      )}
      {settings && (
        <Modal title="Search settings" close={() => setSettings(false)}>
          <p>
            {demo
              ? demoNotice
              : config?.model
                ? "Questions and matching passages are sent to " +
                  config.model +
                  "."
                : "The models run locally. Your document text stays on this server."}
          </p>
          <label>
            Passages to retrieve <strong>{count}</strong>
            <input
              type="range"
              min={1}
              max={10}
              value={count}
              onChange={(e) => setCount(+e.target.value)}
            />
          </label>
          <label>
            Keyword weight <strong>{weight}%</strong>
            <input
              type="range"
              min={5}
              max={95}
              step={5}
              value={weight}
              onChange={(e) => setWeight(+e.target.value)}
            />
          </label>
          <p className="small">
            Hybrid search uses the remaining {100 - weight}% for vector matches.
            Chats and settings last until the page is reloaded.
          </p>
          <div className="actions">
            <button className="primary" onClick={() => setSettings(false)}>
              Done
            </button>
          </div>
        </Modal>
      )}
      {locked && (
        <Modal title="Unlock workspace">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setKey(String(new FormData(e.currentTarget).get("key")));
              void load();
            }}
          >
            <p>{error}</p>
            <input
              type="password"
              aria-label="API key"
              name="key"
              required
              placeholder="API key"
            />
            <button className="primary">
              <KeyRound size={16} />
              Unlock
            </button>
          </form>
        </Modal>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
