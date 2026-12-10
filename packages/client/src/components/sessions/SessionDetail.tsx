import { useState, useEffect } from "react";
import type { Session } from "@heed/shared";
import { useSessionsStore } from "@/stores/sessions.ts";
import { useTemplatesStore } from "@/stores/templates.ts";
import { useModelsStore } from "@/stores/models.ts";
import { useUIStore } from "@/stores/ui.ts";
import { generateNotes } from "@/api/notes.ts";
import { fmtDate, fmtDuration } from "@/lib/format.ts";
import { Tabs } from "@/components/shared/Tabs.tsx";
import { SpeakerView } from "@/components/speakers/SpeakerView.tsx";
import { NotesView } from "@/components/ai-notes/NotesView.tsx";
import { TitleInput } from "./TitleInput.tsx";
import styles from "./SessionDetail.module.css";

interface Props {
	session: Session;
	onBack: () => void;
}

type TabId = "speakers" | "notes";

export function SessionDetail({ session, onBack }: Props) {
	const update = useSessionsStore((s) => s.update);
	const showToast = useUIStore((s) => s.showToast);
	const { templates, load: loadTemplates } = useTemplatesStore();
	const modelsData = useModelsStore((s) => s.data);
	const loadModels = useModelsStore((s) => s.load);

	const [activeTab, setActiveTab] = useState<TabId>("speakers");
	const [templateId, setTemplateId] = useState<string>("general");
	const [generating, setGenerating] = useState(false);
	const [streamingNotes, setStreamingNotes] = useState("");
	const [speakerNames, setSpeakerNames] = useState<Record<string, string>>({});
	const [extraContext, setExtraContext] = useState<string>("");

	useEffect(() => { loadTemplates(); loadModels(); }, [loadTemplates, loadModels]);

	const currentModel = modelsData?.models.find((m) => m.id === modelsData.current?.id);
	const fitsGpu = currentModel?.gpu_runtime_ok !== false;

	const meta = [
		fmtDate(session.createdAt),
		session.duration ? fmtDuration(session.duration) : null,
		session.language ? `lang: ${session.language}` : null,
		session.speakers?.length ? `${session.speakers.length} speaker${session.speakers.length > 1 ? "s" : ""}` : null,
	].filter(Boolean).join(" · ");

	const tabs = [
		{ id: "speakers", label: "Speakers" },
		{ id: "notes", label: "AI Notes" },
	];

	const handleRemoveTag = async (tag: string) => {
		const newTags = (session.tags || []).filter((t) => t !== tag);
		await update(session.id, { tags: newTags });
	};

	const handleCopy = () => {
		if (activeTab === "notes") {
			navigator.clipboard.writeText(session.aiNotes || "");
		} else if (session.segments) {
			const text = session.segments.map((s) => `${speakerNames[s.speaker] || s.speaker}: ${s.text}`).join("\n");
			navigator.clipboard.writeText(text);
		}
		showToast("Copied");
	};

	const handleCopyPlain = () => {
		navigator.clipboard.writeText(session.transcript || "");
		showToast("Copied plain text");
	};

	const resolveSpeaker = (raw: string) => speakerNames[raw] || raw;

	const buildLabeledTranscript = () => {
		if (!session.segments || session.segments.length === 0) return session.transcript || "";
		const lines: string[] = [];
		let lastSpeaker = "";
		for (const s of session.segments) {
			const name = resolveSpeaker(s.speaker);
			if (name !== lastSpeaker) {
				lines.push(`\n${name}:`);
				lastSpeaker = name;
			}
			lines.push(s.text);
		}
		return lines.join(" ").trim();
	};

	const handleGenerate = async (forceCpu = false) => {
		if (!session.transcript || generating) return;
		setGenerating(true);
		setStreamingNotes("");
		setActiveTab("notes");
		try {
			let acc = "";
			const labeled = buildLabeledTranscript();
			const speakerLabels = Array.from(new Set((session.speakers || []).map(resolveSpeaker)));
			await generateNotes(
				labeled,
				session.language || "es",
				templateId,
				{
					onToken: (tok) => { acc += tok; setStreamingNotes(acc); },
					onDone: async (full) => {
						setStreamingNotes("");
						await update(session.id, { aiNotes: full });
					},
				},
				forceCpu,
				{
					extraContext: extraContext.trim() || undefined,
					sessionTitle: session.title || undefined,
					sessionTags: session.tags,
					speakers: speakerLabels,
				},
			);
		} catch (e) {
			showToast(`Error: ${(e as Error).message}`);
		} finally {
			setGenerating(false);
		}
	};

	const handleSpeakerRename = async (original: string, newName: string) => {
		if (original === newName) return;
		const newSegments = (session.segments || []).map((s) =>
			s.speaker === original ? { ...s, speaker: newName } : s,
		);
		const newSpeakers = (session.speakers || []).map((s) => (s === original ? newName : s));
		const newEmbeddings: Record<string, number[]> = { ...(session.embeddings || {}) };
		if (newEmbeddings[original]) {
			newEmbeddings[newName] = newEmbeddings[original];
			delete newEmbeddings[original];
		}
		await update(session.id, {
			segments: newSegments,
			speakers: newSpeakers,
			embeddings: newEmbeddings,
		});
		setSpeakerNames((prev) => {
			const { [original]: _omit, ...rest } = prev;
			return rest;
		});
		showToast(`Renamed to ${newName}`);
	};

	const handleSpeakerMerge = async (from: string, into: string) => {
		const newSegments = (session.segments || []).map((s) =>
			s.speaker === from ? { ...s, speaker: into } : s,
		);
		const newSpeakers = (session.speakers || []).filter((s) => s !== from);
		await update(session.id, { segments: newSegments, speakers: newSpeakers });
		showToast("Merged");
	};

	const displayNotes = streamingNotes || session.aiNotes || "";
	const isStreaming = !!streamingNotes && generating;

	return (
		<div>
			<div className={styles.header}>
				<TitleInput sessionId={session.id} value={session.title || ""} tags={session.tags || []} />
				<div className={styles.actions}>
					<button className={styles.btn} onClick={onBack}>← Back</button>
				</div>
			</div>

			<div className={styles.meta}>{meta}</div>

			{(session.tags && session.tags.length > 0) && (
				<div className={styles.tagsRow}>
					{session.tags.map((t) => (
						<span key={t} className={styles.tag}>
							#{t}
							<span className={styles.tagRemove} onClick={() => handleRemoveTag(t)}>×</span>
						</span>
					))}
				</div>
			)}

			<Tabs tabs={tabs} active={activeTab} onChange={(id) => setActiveTab(id as TabId)} />

			{activeTab === "speakers" && (
				<SpeakerView
					segments={session.segments || []}
					speakers={session.speakers || []}
					embeddings={session.embeddings}
					speakerNames={speakerNames}
					onRename={handleSpeakerRename}
					onMerge={handleSpeakerMerge}
					emptyMessage="No speaker segments in this session yet."
					animateEmpty={false}
				/>
			)}

			{activeTab === "notes" && (
				<>
					<NotesView
						notes={displayNotes}
						streaming={isStreaming}
						placeholder='Click "Generate AI notes" below'
					/>
					<details className={styles.contextPanel}>
						<summary className={styles.contextSummary}>
							+ Add context for the AI
							{extraContext.trim() && <span className={styles.contextBadge}> · {extraContext.trim().length} chars</span>}
						</summary>
						<textarea
							className={styles.contextTextarea}
							placeholder={"e.g. This is a working session between Alex (dev) and Sam (director) about the heed launch. Sam is not technical. The project is a self-hosted Granola alternative."}
							value={extraContext}
							onChange={(e) => setExtraContext(e.target.value)}
							rows={4}
						/>
						<div className={styles.contextHint}>
							Title, tags and speaker names are sent automatically. Use this box for anything extra the LLM should know (who are the people, what is the project, what you want the notes to emphasize).
						</div>
					</details>
				</>
			)}

			{activeTab === "notes" && !fitsGpu && !generating && (
				<div className={styles.gpuWarn}>
					<span className={styles.gpuWarnText}>
						{currentModel?.name || "Current model"} doesn't fit in your GPU right now. It will run on CPU (~3-4x slower).
					</span>
				</div>
			)}

			<div className={styles.actionsRow} style={{ marginTop: "12px" }}>
				<button className={styles.btn} onClick={handleCopy}>Copy</button>
				{activeTab === "speakers" && (
					<button className={styles.btn} onClick={handleCopyPlain}>Copy plain text</button>
				)}
				{activeTab === "notes" && (
					<>
						<select
							className={styles.templateSelect}
							value={templateId}
							onChange={(e) => setTemplateId(e.target.value)}
						>
							{templates.map((t) => (
								<option key={t.id} value={t.id}>{t.name}</option>
							))}
						</select>
						{fitsGpu ? (
							<button className={styles.btn} onClick={() => handleGenerate(false)} disabled={generating}>
								{generating ? "Generating..." : "Generate AI notes"}
							</button>
						) : (
							<button className={styles.btnCpu} onClick={() => handleGenerate(true)} disabled={generating}>
								{generating ? "Generating on CPU..." : "Generate on CPU"}
							</button>
						)}
					</>
				)}
			</div>
		</div>
	);
}
