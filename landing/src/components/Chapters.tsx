import React, { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ArrowDown,
  ArrowUpRight,
  Check,
  Copy,
  GitMerge,
  Layers,
  Pause,
  Pin,
  Play,
  RotateCcw,
  Sparkles,
  Undo2,
  Wrench,
} from 'lucide-react';
import {
  buildRoadActors,
  getActorPose,
  getBestCamerasForPoint,
  QC_METADATA,
  QcIssueId,
} from '../engine/sceneData';
import { BrandLogo } from './BrandLogo';
import { MultiFrameTileCanvas, MultiFrameTileSpec } from './MultiFrameTileCanvas';
import { ThemeMode, cn } from '../lib/utils';

/* ───────────────────────────────────────────────────────────────────────────
   CHAPTER 01 — HERO (Aerial +35.5° full-bleed living intersection)
   ─────────────────────────────────────────────────────────────────────────── */
interface HeroChapterProps {
  autoLabelOn: boolean;
  onToggleAutoLabel: (val: boolean) => void;
  explodeZ: boolean;
  onToggleExplodeZ: () => void;
  isPlaying: boolean;
  onTogglePlay: () => void;
  frame: number;
  onScrubFrame: (frame: number) => void;
  onScrollNext: () => void;
}

export const HeroChapter: React.FC<HeroChapterProps> = ({
  autoLabelOn,
  onToggleAutoLabel,
  explodeZ,
  onToggleExplodeZ,
  isPlaying,
  onTogglePlay,
  frame,
  onScrubFrame,
  onScrollNext,
}) => {
  return (
    <section
      id="ch-hero"
      className="pointer-events-none relative flex min-h-[100svh] flex-col justify-between px-6 pt-22 pb-8 sm:px-10 sm:pb-10"
    >
      {/* Feather-invisible corner paper wash for razor-sharp serif legibility */}
      <div
        className="pointer-events-none absolute bottom-0 left-0 h-[380px] w-[640px] max-w-full -z-10"
        style={{
          background:
            'radial-gradient(ellipse 84% 78% at 12% 88%, var(--bg) 0%, color-mix(in srgb, var(--bg) 90%, transparent) 48%, transparent 100%)',
        }}
      />

      {/* Quiet spatial hint */}
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7, delay: 0.15, ease: [0.22, 1, 0.36, 1] }}
        className="flex items-center gap-2.5 font-mono-tech text-[11px] font-medium tracking-[0.08em] uppercase text-[var(--ink-2)]"
      >
        <span className="inline-block h-2 w-2 rounded-full bg-[var(--signal)]" />
        <span>Kéo để xoay 3D · Vòng lặp vô tận</span>
      </motion.div>

      <div className="flex flex-col items-start justify-between gap-6 lg:flex-row lg:items-end">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.85, delay: 0.2, ease: [0.22, 1, 0.36, 1] }}
          className="max-w-lg"
        >
          <h1 className="font-serif-display text-[48px] leading-[1.0] font-normal tracking-[-0.022em] text-[var(--ink)] sm:text-[64px] lg:text-[74px]">
            Point cloud,
            <br />
            <span className="italic">tự định hình</span>
            <span className="text-[var(--signal)]">.</span>
          </h1>
          <div className="mt-4 flex items-center gap-5">
            <span className="font-mono-tech text-[12px] font-medium tracking-[0.06em] uppercase text-[var(--ink-2)]">
              3D LiDAR · CVAT Sidecar
            </span>
            <button
              type="button"
              data-interactive="true"
              onClick={onScrollNext}
              className="pointer-events-auto inline-flex items-center gap-1.5 font-mono-tech text-[11.5px] font-medium uppercase tracking-[0.06em] text-[var(--ink-2)] transition-colors hover:text-[var(--signal)] cursor-pointer"
            >
              <span>Cuộn xuống</span>
              <ArrowDown className="h-3.5 w-3.5 animate-bounce" />
            </button>
          </div>
        </motion.div>

        {/* Tactile Braun / Teenage Engineering instrument bar */}
        <motion.div
          data-interactive="true"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.85, delay: 0.32, ease: [0.22, 1, 0.36, 1] }}
          className="pointer-events-auto flex flex-wrap items-center gap-2 sm:mr-10"
        >
          <div className="vellum flex items-center rounded-full p-1">
            <button
              type="button"
              onClick={() => onToggleAutoLabel(false)}
              className={cn(
                'relative rounded-full px-4 py-1.5 font-mono-tech text-[11px] font-medium uppercase tracking-[0.06em] transition-colors cursor-pointer whitespace-nowrap',
                !autoLabelOn ? 'text-[var(--bg)]' : 'text-[var(--ink-2)] hover:text-[var(--ink)]'
              )}
            >
              {!autoLabelOn && (
                <motion.span
                  layoutId="hero-mode-pill"
                  transition={{ type: 'spring', stiffness: 380, damping: 30 }}
                  className="absolute inset-0 rounded-full bg-[var(--ink)]"
                />
              )}
              <span className="relative z-10">Raw</span>
            </button>
            <button
              type="button"
              onClick={() => onToggleAutoLabel(true)}
              className={cn(
                'relative inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 font-mono-tech text-[11px] font-medium uppercase tracking-[0.06em] transition-colors cursor-pointer whitespace-nowrap',
                autoLabelOn ? 'text-[#f4f1ea]' : 'text-[var(--ink-2)] hover:text-[var(--ink)]'
              )}
            >
              {autoLabelOn && (
                <motion.span
                  layoutId="hero-mode-pill"
                  transition={{ type: 'spring', stiffness: 380, damping: 30 }}
                  className="absolute inset-0 rounded-full bg-[var(--signal)]"
                />
              )}
              <Sparkles className="relative z-10 h-3.5 w-3.5" />
              <span className="relative z-10">Auto-Label</span>
            </button>
          </div>

          <button
            type="button"
            onClick={onToggleExplodeZ}
            className={cn(
              'inline-flex items-center gap-1.5 rounded-full px-4 py-2 font-mono-tech text-[11px] font-medium uppercase tracking-[0.06em] transition-all cursor-pointer whitespace-nowrap active:scale-95',
              explodeZ
                ? 'bg-[var(--ink)] text-[var(--bg)] border border-[var(--ink)] shadow-sm'
                : 'vellum text-[var(--ink)] hover:border-[var(--hairline-strong)]'
            )}
          >
            <Layers className="h-3.5 w-3.5" />
            <span>Tách lớp Z</span>
          </button>

          <div className="vellum flex items-center gap-2.5 rounded-full px-4 py-2">
            <button
              type="button"
              onClick={onTogglePlay}
              className="text-[var(--ink)] hover:text-[var(--signal)] transition-colors cursor-pointer"
              aria-label={isPlaying ? 'Tạm dừng scene' : 'Chạy scene'}
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            </button>
            <input
              type="range"
              min={0}
              max={39}
              step={1}
              value={frame % 40}
              onChange={(e) => onScrubFrame(Number(e.target.value))}
              aria-label="Frame timeline"
              className="rams-slider w-20 sm:w-24"
            />
            <span className="font-mono-tech w-9 text-right text-[11px] font-medium text-[var(--ink)]">
              f{String(frame % 40).padStart(2, '0')}
            </span>
          </div>
        </motion.div>
      </div>
    </section>
  );
};

/* ───────────────────────────────────────────────────────────────────────────
   CHAPTER 02 — GLOBAL MAP & CHECKID (Dramatic 1 Frame vs Chồng 40 Frame!)
   ─────────────────────────────────────────────────────────────────────────── */
interface GlobalMapChapterProps {
  stackFrames: number;
  onChangeStackFrames: (n: number) => void;
  showTraj: boolean;
  onToggleTraj: () => void;
  showCheckId: boolean;
  onToggleCheckId: () => void;
  checkIdMerged: boolean;
  onToggleMerge: () => void;
}

export const GlobalMapChapter: React.FC<GlobalMapChapterProps> = ({
  stackFrames,
  onChangeStackFrames,
  showTraj,
  onToggleTraj,
  showCheckId,
  onToggleCheckId,
  checkIdMerged,
  onToggleMerge,
}) => {
  const isStacked = stackFrames >= 20;
  const approxPts = Math.round(1250 + ((stackFrames - 1) / 39) * 5150);

  return (
    <section
      id="ch-global"
      className="pointer-events-none relative flex min-h-[100svh] items-center px-6 py-24 sm:px-10"
    >
      <div
        className="pointer-events-none absolute inset-y-0 left-0 w-[520px] max-w-[92vw] -z-10"
        style={{
          background:
            'linear-gradient(to right, var(--bg) 0%, color-mix(in srgb, var(--bg) 94%, transparent) 62%, transparent 100%)',
        }}
      />

      <div className="w-full max-w-[340px]">
        <div className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--ink-3)]">
          02 / Global Map & CheckID
        </div>
        <h2 className="font-serif-display mt-3 text-[40px] leading-[1.05] font-normal tracking-[-0.02em] text-[var(--ink)] sm:text-[48px]">
          Chồng cả chuỗi.
          <br />
          <span className="italic">Nối</span> track đứt<span className="text-[var(--signal)]">.</span>
        </h2>

        <p className="mt-3.5 text-[14px] leading-[1.6] text-[var(--ink-2)]">
          So sánh ngay 1 frame quét thưa với bản đồ chồng 40 frame theo pose global — hiện rõ 4 mặt xe đỗ, vệt xe chạy và vật thể bị che khuất.
        </p>

        {/* Dramatic 1 Frame vs 40 Frame Segmented Switch + Stack Depth Scrubber */}
        <div data-interactive="true" className="pointer-events-auto mt-5 space-y-3">
          <div className="vellum inline-flex w-full items-center rounded-full p-1">
            <button
              type="button"
              onClick={() => onChangeStackFrames(1)}
              className={cn(
                'flex-1 rounded-full py-1.5 font-mono-tech text-[11px] font-medium uppercase tracking-[0.05em] transition-all cursor-pointer',
                stackFrames === 1
                  ? 'bg-[var(--ink)] text-[var(--bg)] shadow-sm'
                  : 'text-[var(--ink-2)] hover:text-[var(--ink)]'
              )}
            >
              1 Frame thưa
            </button>
            <button
              type="button"
              onClick={() => onChangeStackFrames(40)}
              className={cn(
                'flex-1 rounded-full py-1.5 font-mono-tech text-[11px] font-medium uppercase tracking-[0.05em] transition-all cursor-pointer',
                isStacked
                  ? 'bg-[var(--signal)] text-[#f4f1ea] shadow-sm'
                  : 'text-[var(--ink-2)] hover:text-[var(--ink)]'
              )}
            >
              Chồng 40 Frame
            </button>
          </div>

          <div className="flex items-center gap-3 px-1">
            <input
              type="range"
              min={1}
              max={40}
              step={1}
              value={stackFrames}
              onChange={(e) => onChangeStackFrames(Number(e.target.value))}
              aria-label="Số frame chồng trên Global Map"
              className="rams-slider flex-1"
            />
            <span className="font-mono-tech shrink-0 text-[11.5px] font-medium text-[var(--ink)]">
              {stackFrames}f · ~{approxPts.toLocaleString('en-US')} pts
            </span>
          </div>
        </div>

        {/* Layer toggles */}
        <div
          data-interactive="true"
          className="pointer-events-auto mt-5 divide-y divide-[var(--hairline)] border-t border-b border-[var(--hairline)]"
        >
          {[
            { label: 'Quỹ đạo Ego & Track Splines', on: showTraj, toggle: onToggleTraj },
            { label: 'CheckID · Raycast vật che', on: showCheckId, toggle: onToggleCheckId },
          ].map((layer) => (
            <button
              key={layer.label}
              type="button"
              onClick={layer.toggle}
              className="flex w-full items-center justify-between py-3 text-left text-[13px] transition-colors cursor-pointer"
            >
              <span className={layer.on ? 'text-[var(--ink)] font-medium' : 'text-[var(--ink-3)]'}>
                {layer.label}
              </span>
              <span
                className={cn(
                  'h-2.5 w-2.5 rounded-full transition-colors',
                  layer.on ? 'bg-[var(--signal)]' : 'bg-[var(--hairline-strong)]'
                )}
              />
            </button>
          ))}
        </div>

        {/* Live CheckID Candidate Pair Action */}
        <div
          data-interactive="true"
          className="pointer-events-auto mt-5 flex items-center justify-between gap-3"
        >
          <div>
            <div className="font-mono-tech text-[12px] font-medium text-[var(--ink)]">
              {checkIdMerged ? 'ID #42 · f04→f36' : '#42A → #42B'}
            </div>
            <div className="font-mono-tech text-[11px] text-[var(--ink-3)]">
              {checkIdMerged ? '6f nội suy · occluded ✓' : 'Che sau #04 · điểm 0.91'}
            </div>
          </div>

          <button
            type="button"
            onClick={onToggleMerge}
            className={cn(
              'inline-flex items-center gap-1.5 rounded-full px-4 py-2 font-mono-tech text-[11px] font-medium uppercase tracking-[0.06em] transition-all cursor-pointer active:scale-95 whitespace-nowrap',
              checkIdMerged
                ? 'border border-[var(--sage)] text-[var(--sage)] vellum'
                : 'bg-[var(--signal)] text-[#f4f1ea]'
            )}
          >
            {checkIdMerged ? (
              <>
                <Undo2 className="h-3.5 w-3.5" />
                <span>Tách lại</span>
              </>
            ) : (
              <>
                <GitMerge className="h-3.5 w-3.5" />
                <span>Merge ID</span>
              </>
            )}
          </button>
        </div>

        <div className="mt-5 font-mono-tech text-[11px] leading-relaxed text-[var(--ink-3)]">
          CheckID · recall 93%, precision top 10 = 100% (166 chỗ cắt track GT, 10 scene)
        </div>
      </div>
    </section>
  );
};

/* ───────────────────────────────────────────────────────────────────────────
   CHAPTER 03 — MULTI-FRAME MODE (Batch-edit 1 track across frames in 2D ortho)
   ─────────────────────────────────────────────────────────────────────────── */
const INITIAL_TILES: MultiFrameTileSpec[] = [
  { frame: 12, dx: 6, dy: -4, dz: 6, dyaw: 9, scaleL: 0.86, sizeWarn: true, pts: 42 },
  { frame: 13, dx: 4, dy: -2, dz: 4, dyaw: 6, scaleL: 0.92, pts: 58 },
  { frame: 14, dx: 0, dy: 0, dz: 0, dyaw: 0, scaleL: 1.0, pinned: true, pts: 118 },
  { frame: 15, dx: -5, dy: 3, dz: -3, dyaw: -7, scaleL: 0.96, pts: 94 },
  { frame: 16, dx: -7, dy: 4, dz: 5, dyaw: -11, scaleL: 0.82, sizeWarn: true, pts: 64 },
  { frame: 17, dx: 3, dy: 3, dz: 2, dyaw: 5, scaleL: 0.94, pts: 79 },
  { frame: 18, dx: -4, dy: -3, dz: -4, dyaw: -6, scaleL: 1.08, sizeWarn: true, pts: 88 },
  { frame: 19, dx: 5, dy: 2, dz: 3, dyaw: 8, scaleL: 0.91, pts: 51 },
];

interface MultiFrameChapterProps {
  theme: ThemeMode;
}

export const MultiFrameChapter: React.FC<MultiFrameChapterProps> = ({ theme }) => {
  const [layout, setLayout] = useState<'grid8' | 'grid4'>('grid8');
  const [view, setView] = useState<'top' | 'side' | 'front'>('top');
  const [snapped, setSnapped] = useState(false);
  const [sizeSynced, setSizeSynced] = useState(false);
  const [yawDelta, setYawDelta] = useState(0);
  const [pinnedFrame, setPinnedFrame] = useState(14);
  const [historyNote, setHistoryNote] = useState('Sẵn sàng · 3 frame lệch kích thước');

  const visibleTiles = (layout === 'grid4' ? INITIAL_TILES.slice(1, 5) : INITIAL_TILES).map((t) => ({
    ...t,
    pinned: t.frame === pinnedFrame,
  }));

  const hasChanges = snapped || sizeSynced || yawDelta !== 0;

  const handleSnapSequence = () => {
    setSnapped(true);
    setSizeSynced(true);
    setYawDelta(0);
    setHistoryNote('Đã áp dụng · 8 frame · 1 bước Undo · giữ ID #04');
  };

  const handleSyncSize = () => {
    setSizeSynced(true);
    setHistoryNote(`Đồng bộ L/W/H từ mốc 📌 f${pinnedFrame} · giữ mặt hướng sensor`);
  };

  const handleUndo = () => {
    setSnapped(false);
    setSizeSynced(false);
    setYawDelta(0);
    setHistoryNote('Ctrl+Z · hoàn tác cả 8 frame trong 1 bước');
  };

  return (
    <section
      id="ch-multiframe"
      data-interactive="true"
      className="relative flex min-h-[100svh] flex-col justify-center px-6 py-24 sm:px-12 lg:px-16"
    >
      <div className="mx-auto w-full max-w-5xl">
        <div className="flex flex-col gap-5 border-b border-[var(--hairline)] pb-6 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <div className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--ink-3)]">
              03 / Multi-Frame Mode · Canvas 2D
            </div>
            <h2 className="font-serif-display mt-2 text-[40px] leading-[1.05] font-normal tracking-[-0.02em] text-[var(--ink)] sm:text-[48px]">
              Một track, <span className="italic">sửa hàng loạt</span>
              <span className="text-[var(--signal)]">.</span>
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="vellum flex items-center rounded-full p-0.5 font-mono-tech text-[11px] font-medium uppercase">
              {(['top', 'side', 'front'] as const).map((v) => (
                <button
                  key={v}
                  type="button"
                  onClick={() => setView(v)}
                  className={cn(
                    'rounded-full px-3 py-1 transition-colors cursor-pointer',
                    view === v ? 'bg-[var(--ink)] text-[var(--bg)]' : 'text-[var(--ink-2)] hover:text-[var(--ink)]'
                  )}
                >
                  {v}
                </button>
              ))}
            </div>

            <div className="vellum flex items-center rounded-full p-0.5 font-mono-tech text-[11px] font-medium uppercase">
              {(['grid4', 'grid8'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setLayout(m)}
                  className={cn(
                    'rounded-full px-3 py-1 transition-colors cursor-pointer',
                    layout === m ? 'bg-[var(--ink)] text-[var(--bg)]' : 'text-[var(--ink-2)] hover:text-[var(--ink)]'
                  )}
                >
                  {m === 'grid4' ? '4 ô' : '8 ô'}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleSyncSize}
              className="vellum rounded-full px-3.5 py-1.5 font-mono-tech text-[11px] font-medium uppercase tracking-[0.05em] text-[var(--ink)] hover:border-[var(--hairline-strong)] cursor-pointer active:scale-95 whitespace-nowrap"
            >
              Sync size
            </button>

            <button
              type="button"
              onClick={handleSnapSequence}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 font-mono-tech text-[11px] font-medium uppercase tracking-[0.05em] transition-all cursor-pointer active:scale-95 whitespace-nowrap',
                snapped
                  ? 'border border-[var(--sage)] text-[var(--sage)] vellum'
                  : 'bg-[var(--signal)] text-[#f4f1ea]'
              )}
            >
              <Sparkles className="h-3.5 w-3.5" />
              <span>{snapped ? 'Snapped ✓' : 'Snap sequence'}</span>
            </button>

            <button
              type="button"
              onClick={handleUndo}
              disabled={!hasChanges}
              className="vellum inline-flex items-center gap-1 rounded-full px-3 py-1.5 font-mono-tech text-[11px] font-medium uppercase text-[var(--ink)] disabled:opacity-35 cursor-pointer"
              title="1 bước Ctrl+Z cho cả lô"
            >
              <Undo2 className="h-3.5 w-3.5" />
              <span>Ctrl+Z</span>
            </button>
          </div>
        </div>

        {/* Hairline Ortho Drafting Sheet */}
        <div className="grid grid-cols-2 border-b border-[var(--hairline)] sm:grid-cols-4">
          {visibleTiles.map((tile, idx) => {
            const isWarn = !snapped && !sizeSynced && tile.sizeWarn && !tile.pinned;
            return (
              <div
                key={tile.frame}
                className={cn(
                  'group relative p-4 transition-colors hover:bg-[color-mix(in_srgb,var(--ink)_4%,transparent)]',
                  idx % 2 === 1 && 'border-l border-[var(--hairline)]',
                  idx % 4 !== 0 && 'sm:border-l sm:border-[var(--hairline)]',
                  idx >= 2 && 'border-t border-[var(--hairline)]',
                  idx < 4 && 'sm:border-t-0'
                )}
              >
                <div className="mb-2 flex items-center justify-between font-mono-tech text-[11px]">
                  <span
                    className={cn(
                      'font-medium',
                      tile.pinned
                        ? 'text-[var(--sage)]'
                        : isWarn
                        ? 'text-[var(--signal)]'
                        : 'text-[var(--ink)]'
                    )}
                  >
                    F#{tile.frame} · {tile.pts} pts
                  </span>
                  <button
                    type="button"
                    onClick={() => setPinnedFrame(tile.frame)}
                    title="Ghim frame làm mốc tham chiếu"
                    className={cn(
                      'inline-flex items-center gap-0.5 cursor-pointer transition-opacity text-[10.5px]',
                      tile.pinned
                        ? 'text-[var(--sage)] font-medium opacity-100'
                        : 'text-[var(--ink-3)] opacity-60 hover:opacity-100'
                    )}
                  >
                    <Pin className="h-3 w-3" />
                    {tile.pinned && <span>mốc</span>}
                  </button>
                </div>

                <MultiFrameTileCanvas
                  spec={tile}
                  theme={theme}
                  view={view}
                  snapped={snapped}
                  yawOffsetDeg={yawDelta}
                  sizeSynced={sizeSynced}
                />

                <div className="mt-2 flex items-center justify-between font-mono-tech text-[10px] font-medium uppercase text-[var(--ink-3)]">
                  <span>{view}</span>
                  <span
                    className={
                      isWarn
                        ? 'text-[var(--signal)]'
                        : snapped || tile.pinned
                        ? 'text-[var(--sage)]'
                        : ''
                    }
                  >
                    {tile.pinned ? 'manual ref' : snapped ? 'rts ok' : isWarn ? 'size >5%' : 'auto'}
                  </span>
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-4 font-mono-tech text-[11.5px] text-[var(--ink-2)]">
          <div className="flex items-center gap-3">
            <span className="font-medium uppercase tracking-[0.06em] text-[var(--ink)]">
              Xoay hàng loạt ΔYaw
            </span>
            <input
              type="range"
              min={-18}
              max={18}
              step={1}
              value={yawDelta}
              onChange={(e) => {
                setSnapped(false);
                setYawDelta(Number(e.target.value));
                setHistoryNote(`ΔYaw ${e.target.value}° áp cho mọi frame (trừ mốc 📌 f${pinnedFrame})`);
              }}
              aria-label="Batch delta yaw"
              className="rams-slider w-32"
            />
            <span className="w-10 font-medium text-[var(--ink)]">
              {yawDelta > 0 ? `+${yawDelta}°` : `${yawDelta}°`}
            </span>
          </div>

          <div className="flex items-center gap-3">
            <span className={cn('font-medium', snapped ? 'text-[var(--sage)]' : 'text-[var(--ink-2)]')}>
              {historyNote}
            </span>
            <span className="hidden md:inline text-[var(--ink-3)]">
              · Tối đa 30 ô · 100% Canvas 2D
            </span>
          </div>
        </div>
      </div>
    </section>
  );
};

/* ───────────────────────────────────────────────────────────────────────────
   CHAPTER 04 — 360° BEV BEST VIEW & HEADING (Strict +85° top-down!)
   ─────────────────────────────────────────────────────────────────────────── */
const SELECTABLE_ACTORS = buildRoadActors().filter((a) =>
  ['truck-04', 'car-01', 'van-09', 'ped-12', 'moto-19', 'car-07'].includes(a.id)
);

interface BestViewChapterProps {
  selectedActorId: string;
  frame: number;
  onSelectActor: (id: string) => void;
}

export const BestViewChapter: React.FC<BestViewChapterProps> = ({
  selectedActorId,
  frame,
  onSelectActor,
}) => {
  return (
    <section
      id="ch-bev"
      className="pointer-events-none relative flex min-h-[100svh] items-center px-6 py-24 sm:px-10"
    >
      <div
        className="pointer-events-none absolute inset-y-0 left-0 w-[510px] max-w-[90vw] -z-10"
        style={{
          background:
            'linear-gradient(to right, var(--bg) 0%, color-mix(in srgb, var(--bg) 93%, transparent) 60%, transparent 100%)',
        }}
      />

      <div className="w-full max-w-[320px]">
        <div className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--ink-3)]">
          04 / 360° Best View & Heading
        </div>
        <h2 className="font-serif-display mt-3 text-[40px] leading-[1.05] font-normal tracking-[-0.02em] text-[var(--ink)] sm:text-[48px]">
          Sáu camera,
          <br />
          <span className="italic">chọn đúng</span> chiều<span className="text-[var(--signal)]">.</span>
        </h2>

        <p className="mt-3.5 text-[14px] leading-[1.6] text-[var(--ink-2)]">
          Tự nổi camera nhìn rõ nhất, chiếu 3D→2D và đọc đầu/đuôi xe, hướng người đi bộ bằng{' '}
          <strong className="font-semibold text-[var(--ink)]">model hướng tự train</strong> (ConvNeXt-Tiny, bỏ phiếu
          theo cả track).
        </p>

        <div
          data-interactive="true"
          className="pointer-events-auto mt-6 divide-y divide-[var(--hairline)] border-t border-b border-[var(--hairline)]"
        >
          {SELECTABLE_ACTORS.map((a) => {
            const selected = selectedActorId === a.id;
            const pose = getActorPose(a, frame);
            const liveBestShort = getBestCamerasForPoint(pose.x, pose.y).best.short;
            const isManual = a.source === 'manual';
            return (
              <button
                key={a.id}
                type="button"
                onClick={() => onSelectActor(a.id)}
                className={cn(
                  'group flex w-full items-center justify-between py-3 text-left transition-colors cursor-pointer',
                  selected ? 'text-[var(--signal)]' : 'text-[var(--ink-2)] hover:text-[var(--ink)]'
                )}
              >
                <span className="flex items-center gap-2.5 font-mono-tech text-[12px]">
                  <span
                    className={cn(
                      'h-2 w-2 rounded-full transition-transform',
                      selected
                        ? 'scale-125 bg-[var(--signal)]'
                        : isManual
                        ? 'bg-[var(--sage)]'
                        : 'bg-[var(--ink-3)] opacity-55 group-hover:opacity-100'
                    )}
                  />
                  <span className={selected ? 'font-semibold' : 'font-medium'}>{a.trackLabel}</span>
                  {isManual && (
                    <span className="text-[10px] font-semibold uppercase text-[var(--sage)]">
                      manual
                    </span>
                  )}
                </span>
                <span className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.05em] whitespace-nowrap">
                  {selected ? `★ ${liveBestShort}` : liveBestShort}
                </span>
              </button>
            );
          })}
        </div>

        <div className="mt-5 font-mono-tech text-[11px] leading-relaxed text-[var(--ink-3)]">
          <div>YOLO26x-seg (nuImages) · Pose · CLIP</div>
          <div>Đúng đầu/đuôi · xe con 96.3% · người 87.6%</div>
        </div>
      </div>
    </section>
  );
};

/* ───────────────────────────────────────────────────────────────────────────
   CHAPTER 05 — FIT GROUND & AUTO QC (-8° BELOW-GROUND grazing camera!)
   ─────────────────────────────────────────────────────────────────────────── */
const QC_ORDER: QcIssueId[] = ['floating', 'kerb', 'flip180', 'duplicate'];

interface AutoQcChapterProps {
  activeQcIssue: QcIssueId;
  onSelectQc: (id: QcIssueId) => void;
  fixedIssues: Record<QcIssueId, boolean>;
  onToggleFix: (id: QcIssueId) => void;
  surgicalUndone: boolean;
  onToggleUndo: () => void;
}

export const AutoQcChapter: React.FC<AutoQcChapterProps> = ({
  activeQcIssue,
  onSelectQc,
  fixedIssues,
  onToggleFix,
  surgicalUndone,
  onToggleUndo,
}) => {
  return (
    <section
      id="ch-qc"
      className="pointer-events-none relative flex min-h-[100svh] items-center px-6 py-24 sm:px-10"
    >
      <div
        className="pointer-events-none absolute inset-y-0 left-0 w-[530px] max-w-[92vw] -z-10"
        style={{
          background:
            'linear-gradient(to right, var(--bg) 0%, color-mix(in srgb, var(--bg) 94%, transparent) 62%, transparent 100%)',
        }}
      />

      <div className="w-full max-w-[355px]">
        <div className="font-mono-tech text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--ink-3)]">
          05 / Fit Ground & QC · Góc dưới đất (-8°)
        </div>
        <h2 className="font-serif-display mt-3 text-[40px] leading-[1.05] font-normal tracking-[-0.02em] text-[var(--ink)] sm:text-[48px]">
          Chạm đất.
          <br />
          <span className="italic">Đúng dốc</span>
          <span className="text-[var(--signal)]">.</span>
        </h2>

        <p className="mt-3 font-mono-tech text-[11.5px] font-medium leading-relaxed text-[var(--ink-2)]">
          Patchwork++ · GroundGrid · TRAVEL · Fallback L1–L5
        </p>

        <div
          data-interactive="true"
          className="pointer-events-auto mt-5 divide-y divide-[var(--hairline)] border-t border-b border-[var(--hairline)]"
        >
          {QC_ORDER.map((id) => {
            const meta = QC_METADATA[id];
            const active = activeQcIssue === id;
            const fixed = fixedIssues[id];

            return (
              <div key={id} className="py-3.5">
                <button
                  type="button"
                  onClick={() => onSelectQc(id)}
                  className="flex w-full items-baseline justify-between gap-2 text-left cursor-pointer"
                >
                  <div className="flex items-center gap-2.5">
                    <span
                      className={cn(
                        'h-2 w-2 shrink-0 rounded-full',
                        fixed
                          ? 'bg-[var(--sage)]'
                          : active
                          ? 'bg-[var(--signal)]'
                          : 'bg-[var(--ink-3)] opacity-55'
                      )}
                    />
                    <span
                      className={cn(
                        'text-[13.5px] transition-colors',
                        active
                          ? 'font-semibold text-[var(--ink)]'
                          : 'font-medium text-[var(--ink-2)] hover:text-[var(--ink)]'
                      )}
                    >
                      {meta.title}
                    </span>
                  </div>
                  <span
                    className={cn(
                      'font-mono-tech shrink-0 text-[11px] font-medium',
                      fixed
                        ? 'text-[var(--sage)]'
                        : active
                        ? 'text-[var(--signal)]'
                        : 'text-[var(--ink-3)]'
                    )}
                  >
                    {fixed ? meta.fixedMetric : meta.metric}
                  </span>
                </button>

                <AnimatePresence initial={false}>
                  {active && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      exit={{ opacity: 0, height: 0 }}
                      transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
                      className="overflow-hidden"
                    >
                      <div className="mt-2.5 pl-4 space-y-2.5">
                        <div className="font-mono-tech text-[11px] text-[var(--ink-3)]">
                          {meta.sub}
                        </div>
                        <div className="flex items-center justify-between">
                          <span className="font-mono-tech text-[10.5px] font-medium uppercase text-[var(--ink-3)]">
                            {meta.code} · {meta.severity}
                          </span>
                          <button
                            type="button"
                            onClick={() => onToggleFix(id)}
                            className={cn(
                              'inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 font-mono-tech text-[11px] font-medium uppercase tracking-[0.05em] transition-all cursor-pointer active:scale-95',
                              fixed
                                ? 'border border-[var(--sage)] text-[var(--sage)]'
                                : 'bg-[var(--signal)] text-[#f4f1ea]'
                            )}
                          >
                            {fixed ? (
                              <>
                                <RotateCcw className="h-3.5 w-3.5" />
                                <span>Hoàn lại</span>
                              </>
                            ) : (
                              <>
                                <Wrench className="h-3.5 w-3.5" />
                                <span>{meta.fixLabel}</span>
                              </>
                            )}
                          </button>
                        </div>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            );
          })}
        </div>

        <div data-interactive="true" className="pointer-events-auto mt-5 flex items-center justify-between">
          <button
            type="button"
            onClick={onToggleUndo}
            className={cn(
              'vellum inline-flex items-center gap-2 rounded-full px-4 py-2 font-mono-tech text-[11px] font-medium uppercase tracking-[0.06em] transition-all cursor-pointer active:scale-95',
              surgicalUndone
                ? 'border border-[var(--sage)] text-[var(--sage)]'
                : 'text-[var(--ink)] hover:border-[var(--hairline-strong)]'
            )}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>{surgicalUndone ? 'Khôi phục Auto' : 'Surgical Undo'}</span>
          </button>
          <span className="font-mono-tech text-[11px] font-medium text-[var(--sage)]">
            {surgicalUndone ? 'Manual còn nguyên ✓' : '2 manual · 7 auto'}
          </span>
        </div>
      </div>
    </section>
  );
};

/* ───────────────────────────────────────────────────────────────────────────
   CHAPTER 06 — SWISS BENCHMARKS (Top standalone strengths, zero deltas!)
   ─────────────────────────────────────────────────────────────────────────── */
type DataSlice = 'eval' | 'tracking' | 'qc';

export const MetricsDeployChapter: React.FC = () => {
  const [slice, setSlice] = useState<DataSlice>('eval');
  const [deployMode, setDeployMode] = useState<'gpu' | 'local'>('gpu');
  const [copied, setCopied] = useState(false);

  const cmd =
    deployMode === 'gpu'
      ? './cvat-ui-integration/build-and-deploy.sh --pull --gpu'
      : './cvat-ui-integration/build-and-deploy.sh';

  const copyCmd = async () => {
    try {
      await navigator.clipboard.writeText(cmd);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore restricted clipboard
    }
  };

  return (
    <section
      id="ch-deploy"
      data-interactive="true"
      className="relative flex min-h-[100svh] flex-col justify-between px-6 pt-26 pb-10 sm:px-12 lg:px-20"
    >
      <div className="mx-auto w-full max-w-5xl">
        {/* Eyebrow */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--hairline)] pb-4">
          <span className="font-mono-tech text-[11.5px] font-medium uppercase tracking-[0.1em] text-[var(--ink-2)]">
            06 / Đánh giá định lượng (Benchmark)
          </span>
          <span className="font-mono-tech text-[11px] text-[var(--ink-3)]">
            50 scene val chính thức nuScenes · 2,014 frame · 40,162 hộp GT · chỉ chấm, không chỉnh tham số
          </span>
        </div>

        {/* Giant Swiss Hairline Numerals — Standard research perception metrics */}
        <div className="grid grid-cols-2 border-b border-[var(--hairline)] sm:grid-cols-4">
          {[
            { num: '0.605', unit: '', label: '3D mAP · nuScenes 10 class', sub: 'Guideline 8 class (mô phỏng): 0.527', accent: true },
            { num: '82.2', unit: '%', label: 'Recall @ 2m', sub: 'Precision 69.4% · 82.3% sau ngưỡng ghi', accent: false },
            { num: '12.1', unit: '°', label: 'Sai số yaw trung bình', sub: 'Hộp lật 180°: 2.0% · IoU 3D 0.565', accent: false },
            { num: '85', unit: '%', label: 'Nhanh hơn gán tay', sub: '9.7 s so với 65.5 s / hộp đúng (đo thử)', accent: true },
          ].map((stat, i) => (
            <motion.div
              key={stat.label}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.3 }}
              transition={{ duration: 0.65, delay: i * 0.08, ease: [0.22, 1, 0.36, 1] }}
              className={cn(
                'py-8 sm:py-10',
                i % 2 === 1 && 'pl-6 border-l border-[var(--hairline)]',
                i >= 2 && 'border-t border-[var(--hairline)] sm:border-t-0 sm:border-l sm:pl-8',
                i === 1 && 'sm:pl-8'
              )}
            >
              <div
                className={cn(
                  'font-serif-display text-5xl font-normal tracking-[-0.03em] sm:text-6xl lg:text-[64px] leading-none',
                  stat.accent ? 'italic text-[var(--signal)]' : 'text-[var(--ink)]'
                )}
              >
                {stat.num}
                {stat.unit && (
                  <span className={cn('not-italic text-2xl sm:text-3xl', stat.unit === 'm' && 'ml-1')}>
                    {stat.unit}
                  </span>
                )}
              </div>
              <div className="font-mono-tech mt-3.5 text-[11.5px] font-medium text-[var(--ink-2)]">
                {stat.label}
              </div>
              <div className="font-mono-tech mt-1 text-[10.5px] text-[var(--ink-3)]">
                {stat.sub}
              </div>
            </motion.div>
          ))}
        </div>

        {/* Aggregate research benchmark tabs (zero per-job IDs, zero before/after noise) */}
        <div className="py-8 border-b border-[var(--hairline)]">
          <div className="flex flex-wrap items-center gap-6 font-mono-tech text-[12px] font-medium uppercase tracking-[0.06em]">
            {[
              { id: 'eval' as const, label: 'AP theo class' },
              { id: 'tracking' as const, label: 'Tracking & Công cụ 3D' },
              { id: 'qc' as const, label: 'Auto QC tổng hợp' },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setSlice(t.id)}
                className={cn(
                  'relative pb-2 transition-colors cursor-pointer',
                  slice === t.id ? 'text-[var(--ink)]' : 'text-[var(--ink-3)] hover:text-[var(--ink)]'
                )}
              >
                {t.label}
                {slice === t.id && (
                  <motion.span
                    layoutId="slice-underline"
                    className="absolute right-0 bottom-0 left-0 h-[2px] bg-[var(--signal)]"
                  />
                )}
              </button>
            ))}
          </div>

          <AnimatePresence mode="wait">
            <motion.div
              key={slice}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.22 }}
              className="mt-6"
            >
              <div className="grid grid-cols-1 gap-x-12 gap-y-4 sm:grid-cols-2">
                {(slice === 'eval'
                  ? [
                      { k: 'Motorcycle · AP (recall 87.2%)', v: 81.9, text: '0.819', hi: true },
                      { k: 'Pedestrian · AP (recall 81.4%)', v: 75.9, text: '0.759', hi: true },
                      { k: 'Car · AP (recall 85.1%, lật 1.4%)', v: 73.1, text: '0.731', hi: true },
                      { k: 'Barrier · AP (recall 82.1%)', v: 67.3, text: '0.673' },
                      { k: 'Truck · AP (recall 68.2%)', v: 42.0, text: '0.420' },
                      { k: 'Trailer · AP (recall 44.8%, điểm yếu)', v: 24.4, text: '0.244' },
                    ]
                  : slice === 'tracking'
                  ? [
                      { k: 'Fix 180° Flips · Precision / Recall (228 frame)', v: 100, text: '100%', hi: true },
                      { k: 'Fit Ground · Đáy lệch < 10 cm so với GT (mục tiêu 90%)', v: 53.3, text: '53.3%' },
                      { k: 'CheckID · Recall nối track đứt (P@10 = 100%)', v: 93, text: '93.0%', hi: true },
                      { k: 'Snap Sequence · Tâm < 0.3 m (AOE 2.0° · ADE 0.27 m)', v: 71.3, text: '71.3%' },
                    ]
                  : [
                      { k: 'Bất thường kích thước · Recall tổng hợp', v: 99.9, text: '99.9%', hi: true },
                      { k: 'Lật hướng 180° · Recall tổng hợp', v: 98.0, text: '98.0%', hi: true },
                      { k: 'Nổi / chìm mặt đất (Δz ≥ 0.40 m) · Recall', v: 97.5, text: '97.5%' },
                      { k: 'Trùng lặp cuboid (IoU ≥ 0.30) · Recall', v: 96.3, text: '96.3%' },
                    ]
                ).map((row, idx) => (
                  <div key={row.k} className="space-y-2">
                    <div className="flex items-baseline justify-between gap-2 text-[13px]">
                      <span className="font-medium text-[var(--ink-2)]">{row.k}</span>
                      <span
                        className={cn(
                          'font-mono-tech shrink-0 text-[12.5px] font-semibold',
                          row.hi ? 'text-[var(--signal)]' : 'text-[var(--ink)]'
                        )}
                      >
                        {row.text}
                      </span>
                    </div>
                    <div className="h-[3px] w-full bg-[var(--hairline)] overflow-hidden rounded-full">
                      <motion.div
                        initial={{ scaleX: 0 }}
                        animate={{ scaleX: row.v / 100 }}
                        transition={{ duration: 0.65, delay: idx * 0.06, ease: [0.22, 1, 0.36, 1] }}
                        style={{
                          transformOrigin: 'left',
                          backgroundColor: row.hi ? 'var(--signal)' : 'var(--cobalt)',
                        }}
                        className="h-full w-full"
                      />
                    </div>
                  </div>
                ))}
              </div>

              <p className="mt-5 font-mono-tech text-[11px] leading-relaxed text-[var(--ink-3)]">
                {slice === 'eval'
                  ? 'AP theo khoảng cách tâm 0.5 / 1 / 2 / 4 m như nuScenes · bản chốt hơn bản chỉ thuật toán ở 45/50 scene · đủ 10 class trong báo cáo hệ thống.'
                  : slice === 'tracking'
                  ? 'Làm nhiễu hộp GT rồi chạy công cụ · Fit Ground 10,748 box · Snap 214 track / 3,486 box · CheckID 166 chỗ cắt · Fit Ground và Snap chưa đạt mục tiêu 90%.'
                  : 'Trung bình có trọng số trên 5,670 box GT (3 scene, tiêm lỗi ~8%/loại) · báo nhầm thêm TB 0.43% · quét 11–17 s / chuỗi.'}
              </p>
            </motion.div>
          </AnimatePresence>
        </div>

        {/* Ecosystem capability strip */}
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-[var(--hairline)] py-4 font-mono-tech text-[11px] font-medium uppercase tracking-[0.05em] text-[var(--ink-2)]">
          <span>Cloud GPU · Colab T4</span>
          <span className="text-[var(--ink-3)]">·</span>
          <span>Batch Queue đa task</span>
          <span className="text-[var(--ink-3)]">·</span>
          <span>Hoàn tác 1 bước</span>
          <span className="text-[var(--ink-3)]">·</span>
          <span>Log thời gian duyệt</span>
          <span className="text-[var(--ink-3)]">·</span>
          <span>QC 5 tiêu chí</span>
          <span className="text-[var(--ink-3)]">·</span>
          <span>nuScenes 10 class / Guideline 8 class</span>
        </div>

        {/* Single-line deploy strip */}
        <div className="pt-9 pb-6 flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <div className="font-serif-display text-3xl font-normal tracking-[-0.02em] text-[var(--ink)] sm:text-4xl">
              Một lệnh, <span className="italic">chạy ngay</span>
              <span className="text-[var(--signal)]">.</span>
            </div>
            <div className="mt-2.5 flex items-center gap-4 font-mono-tech text-[11px] font-medium uppercase tracking-[0.08em]">
              <button
                type="button"
                onClick={() => setDeployMode('gpu')}
                className={cn(
                  'cursor-pointer transition-colors',
                  deployMode === 'gpu' ? 'text-[var(--signal)]' : 'text-[var(--ink-3)] hover:text-[var(--ink)]'
                )}
              >
                [ GHCR + GPU ]
              </button>
              <button
                type="button"
                onClick={() => setDeployMode('local')}
                className={cn(
                  'cursor-pointer transition-colors',
                  deployMode === 'local' ? 'text-[var(--signal)]' : 'text-[var(--ink-3)] hover:text-[var(--ink)]'
                )}
              >
                [ Local Build ]
              </button>
            </div>
            <p className="mt-2.5 max-w-md text-[12.5px] leading-[1.55] text-[var(--ink-2)]">
              Số liệu trên đo với detector 2D trên GPU: khi chạy Auto Label, chọn <strong className="font-semibold text-[var(--ink)]">Cloud GPU</strong> hoặc GPU của máy.
            </p>
          </div>

          <button
            type="button"
            onClick={copyCmd}
            className="vellum group flex items-center justify-between gap-4 rounded-full px-5 py-3 text-left transition-all hover:border-[var(--signal)] cursor-pointer active:scale-[0.99] max-w-full overflow-hidden"
          >
            <code className="font-mono-tech truncate text-[12px] sm:text-[13px] font-medium text-[var(--ink)]">
              <span className="mr-2 text-[var(--signal)]">$</span>
              {cmd}
            </code>
            <span className="inline-flex shrink-0 items-center gap-1.5 font-mono-tech text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--ink-2)] group-hover:text-[var(--signal)]">
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-[var(--sage)]" />
                  <span className="text-[var(--sage)]">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy</span>
                </>
              )}
            </span>
          </button>
        </div>
      </div>

      {/* Architectural Drawing Sheet Title-Block Footer */}
      <footer className="mx-auto mt-10 w-full max-w-5xl border-t border-[var(--hairline-strong)] pt-4 flex flex-wrap items-center justify-between gap-4 font-mono-tech text-[11px] font-medium uppercase tracking-[0.08em] text-[var(--ink-2)]">
        <div className="flex items-center gap-4 text-[var(--ink)]">
          <BrandLogo height={12} />
          <span className="text-[var(--ink-3)]">Scale 1:200 BEV</span>
        </div>
        <div className="flex flex-wrap items-center gap-5">
          <span>Bản nộp 13/12/2026</span>
          <span>CVAT v2.85.0</span>
          <a
            href="https://github.com/hungtun/cvat-lidar-3d-autolabel/blob/submission/n1-01b-final/docs/BAO_CAO_HE_THONG.md"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-[var(--ink)] hover:text-[var(--signal)] transition-colors"
          >
            <span>Báo cáo hệ thống</span>
            <ArrowUpRight className="h-3.5 w-3.5" />
          </a>
          <a
            href="https://github.com/hungtun/cvat-lidar-3d-autolabel"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-[var(--ink)] hover:text-[var(--signal)] transition-colors"
          >
            <span>GitHub</span>
            <ArrowUpRight className="h-3.5 w-3.5" />
          </a>
        </div>
      </footer>
    </section>
  );
};
