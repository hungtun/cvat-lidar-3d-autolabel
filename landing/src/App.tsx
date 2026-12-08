import React, { useCallback, useEffect, useRef, useState } from 'react';
import Lenis from 'lenis';
import { ThemeMode } from './lib/utils';
import { QC_METADATA, QcIssueId } from './engine/sceneData';
import { PersistentLidarStage, StageControlState } from './components/PersistentLidarStage';
import { TopChrome } from './components/TopChrome';
import { CursorTelemetry } from './components/CursorTelemetry';
import {
  AutoQcChapter,
  BestViewChapter,
  GlobalMapChapter,
  HeroChapter,
  MetricsDeployChapter,
  MultiFrameChapter,
} from './components/Chapters';

const CHAPTER_IDS = ['ch-hero', 'ch-global', 'ch-multiframe', 'ch-bev', 'ch-qc', 'ch-deploy'];

export function App() {
  const [theme, setTheme] = useState<ThemeMode>('paper');
  const [activeChapter, setActiveChapter] = useState(0);
  const [autoLabelOn, setAutoLabelOn] = useState(true);
  const [explodeZ, setExplodeZ] = useState(false);
  const [isPlaying, setIsPlaying] = useState(true);
  const [frame, setFrame] = useState(18);

  // Ch 02: Global Map & CheckID (1 = sparse single frame .. 40 = full stacked world map!)
  const [globalStackFrames, setGlobalStackFrames] = useState(40);
  const [globalShowTraj, setGlobalShowTraj] = useState(true);
  const [globalShowCheckId, setGlobalShowCheckId] = useState(true);
  const [checkIdMerged, setCheckIdMerged] = useState(false);

  // Ch 04: 360° Best View
  const [selectedActorId, setSelectedActorId] = useState('truck-04');

  // Ch 05: Fit Ground & Auto QC
  const [activeQcIssue, setActiveQcIssue] = useState<QcIssueId>('floating');
  const [fixedIssues, setFixedIssues] = useState<Record<QcIssueId, boolean>>({
    floating: false,
    kerb: false,
    flip180: false,
    duplicate: false,
  });
  const [surgicalUndone, setSurgicalUndone] = useState(false);

  const lenisRef = useRef<Lenis | null>(null);
  const isProgrammaticSnapRef = useRef(false);
  const cursorCoordsRef = useRef({ x: 0, y: 0, z: 0, dist: 0, visible: false });

  const stageStateRef = useRef<StageControlState>({
    theme: 'paper',
    activeChapter: 0,
    scrollProgress: 0,
    autoLabelOn: true,
    sweepTrigger: 0,
    explodeZ: false,
    frame: 18,
    isPlaying: true,
    globalStackFrames: 40,
    globalShowTraj: true,
    globalShowCheckId: true,
    checkIdMerged: false,
    selectedActorId: 'truck-04',
    activeQcIssue: 'floating',
    fixedIssues: { floating: false, kerb: false, flip180: false, duplicate: false },
    surgicalUndone: false,
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    stageStateRef.current.theme = theme;
  }, [theme]);

  useEffect(() => {
    stageStateRef.current.activeChapter = activeChapter;
    if (activeChapter === 4) {
      const qcFrame = QC_METADATA[stageStateRef.current.activeQcIssue].frame;
      setFrame(qcFrame);
      stageStateRef.current.frame = qcFrame;
    }
  }, [activeChapter]);

  useEffect(() => {
    stageStateRef.current.explodeZ = explodeZ;
  }, [explodeZ]);

  useEffect(() => {
    stageStateRef.current.isPlaying = isPlaying;
  }, [isPlaying]);

  useEffect(() => {
    stageStateRef.current.globalStackFrames = globalStackFrames;
  }, [globalStackFrames]);

  useEffect(() => {
    stageStateRef.current.globalShowTraj = globalShowTraj;
  }, [globalShowTraj]);

  useEffect(() => {
    stageStateRef.current.globalShowCheckId = globalShowCheckId;
  }, [globalShowCheckId]);

  useEffect(() => {
    stageStateRef.current.checkIdMerged = checkIdMerged;
  }, [checkIdMerged]);

  useEffect(() => {
    stageStateRef.current.selectedActorId = selectedActorId;
  }, [selectedActorId]);

  useEffect(() => {
    stageStateRef.current.activeQcIssue = activeQcIssue;
  }, [activeQcIssue]);

  useEffect(() => {
    stageStateRef.current.fixedIssues = fixedIssues;
  }, [fixedIssues]);

  useEffect(() => {
    stageStateRef.current.surgicalUndone = surgicalUndone;
  }, [surgicalUndone]);

  const handleToggleAutoLabel = useCallback((val: boolean) => {
    setAutoLabelOn(val);
    stageStateRef.current.autoLabelOn = val;
    if (val) stageStateRef.current.sweepTrigger += 1;
  }, []);

  const handleScrubFrame = useCallback((f: number) => {
    setIsPlaying(false);
    setFrame(f);
    stageStateRef.current.isPlaying = false;
    stageStateRef.current.frame = f;
  }, []);

  const handleCursorWorld = useCallback(
    (c: { x: number; y: number; z: number; dist: number; visible: boolean }) => {
      cursorCoordsRef.current = c;
    },
    []
  );

  // Smooth jump helper that temporarily pauses auto-snap so programmatic scroll finishes cleanly
  const scrollToChapterEl = useCallback((el: HTMLElement, duration = 0.78) => {
    isProgrammaticSnapRef.current = true;
    const lenis = lenisRef.current;
    if (lenis) {
      lenis.scrollTo(el, {
        duration,
        easing: (t) => 1 - Math.pow(1 - t, 3),
        onComplete: () => {
          isProgrammaticSnapRef.current = false;
        },
      });
      // Safety unlock in case interrupted by user input
      window.setTimeout(() => {
        isProgrammaticSnapRef.current = false;
      }, Math.round(duration * 1000) + 120);
    } else {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      window.setTimeout(() => {
        isProgrammaticSnapRef.current = false;
      }, 650);
    }
  }, []);

  const handleJumpChapter = useCallback(
    (id: string) => {
      const el = document.getElementById(id);
      if (el) scrollToChapterEl(el, 0.9);
    },
    [scrollToChapterEl]
  );

  // Lenis inertial smooth scroll + magnetic chapter anchoring (snaps cleanly to chapter center!)
  useEffect(() => {
    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    let snapTimer: number | null = null;
    let wheelAnchorIdx = 0;
    let scrollDir = 0;
    let lastY = window.scrollY;
    let pointerDown = false;

    const getChapterElements = () =>
      CHAPTER_IDS.map((id) => document.getElementById(id)).filter(Boolean) as HTMLElement[];

    const findNearestIndex = () => {
      const els = getChapterElements();
      const mid = window.innerHeight * 0.5;
      let bestIdx = 0;
      let bestDist = Infinity;
      els.forEach((el, idx) => {
        const r = el.getBoundingClientRect();
        const center = r.top + r.height * 0.5;
        const d = Math.abs(center - mid);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = idx;
        }
      });
      return bestIdx;
    };

    const scheduleMagneticSnap = () => {
      if (snapTimer !== null) window.clearTimeout(snapTimer);
      snapTimer = window.setTimeout(() => {
        if (pointerDown || isProgrammaticSnapRef.current) return;
        const els = getChapterElements();
        if (!els.length) return;

        // If user is reading the lower footer of the last chapter when taller than viewport, don't fight them
        const lastEl = els[els.length - 1];
        const lastTop = lastEl.offsetTop;
        if (lastEl.offsetHeight > window.innerHeight + 24 && window.scrollY > lastTop + 16) {
          return;
        }

        // Directional magnetic bias: a modest flick (>14% vh away from settled chapter) steps cleanly to next/prev!
        const anchorEl = els[wheelAnchorIdx] ?? els[0];
        const deltaFromAnchor = window.scrollY - anchorEl.offsetTop;
        const vh = window.innerHeight;
        let targetIdx = findNearestIndex();

        if (
          Math.abs(deltaFromAnchor) > vh * 0.14 &&
          Math.abs(deltaFromAnchor) < vh * 0.52 &&
          targetIdx === wheelAnchorIdx
        ) {
          if (scrollDir > 0 && wheelAnchorIdx < els.length - 1) {
            targetIdx = wheelAnchorIdx + 1;
          } else if (scrollDir < 0 && wheelAnchorIdx > 0) {
            targetIdx = wheelAnchorIdx - 1;
          }
        }

        const targetEl = els[targetIdx];
        if (!targetEl) return;
        const gap = Math.abs(window.scrollY - targetEl.offsetTop);
        wheelAnchorIdx = targetIdx;
        if (gap > 6) {
          scrollToChapterEl(targetEl, 0.62);
        }
      }, 170);
    };

    if (!prefersReduced) {
      const lenis = new Lenis({
        duration: 0.95,
        easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
        smoothWheel: true,
      });
      lenisRef.current = lenis;
      const raf = (time: number) => {
        lenis.raf(time);
        rafId = requestAnimationFrame(raf);
      };
      rafId = requestAnimationFrame(raf);
    }

    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) < 2) return;
      isProgrammaticSnapRef.current = false;
      scrollDir = e.deltaY > 0 ? 1 : -1;
      scheduleMagneticSnap();
    };

    const onScroll = () => {
      const y = window.scrollY;
      if (Math.abs(y - lastY) > 1) {
        scrollDir = y > lastY ? 1 : -1;
        lastY = y;
      }

      const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      stageStateRef.current.scrollProgress = Math.max(0, Math.min(1, y / maxScroll));

      const nearest = findNearestIndex();
      setActiveChapter(nearest);

      if (!isProgrammaticSnapRef.current) {
        scheduleMagneticSnap();
      } else {
        wheelAnchorIdx = nearest;
      }
    };

    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const els = getChapterElements();
      const cur = findNearestIndex();
      if (e.key === 'ArrowDown' || e.key === 'PageDown') {
        if (cur < els.length - 1) {
          e.preventDefault();
          wheelAnchorIdx = cur + 1;
          scrollToChapterEl(els[cur + 1], 0.72);
        }
      } else if (e.key === 'ArrowUp' || e.key === 'PageUp') {
        if (cur > 0) {
          e.preventDefault();
          wheelAnchorIdx = cur - 1;
          scrollToChapterEl(els[cur - 1], 0.72);
        }
      }
    };

    const onPointerDown = () => {
      pointerDown = true;
      if (snapTimer !== null) window.clearTimeout(snapTimer);
    };
    const onPointerUp = () => {
      pointerDown = false;
    };

    window.addEventListener('wheel', onWheel, { passive: true });
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('pointerdown', onPointerDown, { passive: true });
    window.addEventListener('pointerup', onPointerUp, { passive: true });
    onScroll();

    return () => {
      if (snapTimer !== null) window.clearTimeout(snapTimer);
      window.removeEventListener('wheel', onWheel);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointerup', onPointerUp);
      if (rafId) cancelAnimationFrame(rafId);
      if (lenisRef.current) {
        lenisRef.current.destroy();
        lenisRef.current = null;
      }
    };
  }, [scrollToChapterEl]);

  const handleToggleFix = useCallback((id: QcIssueId) => {
    setFixedIssues((prev) => ({ ...prev, [id]: !prev[id] }));
  }, []);

  return (
    <div className="relative min-h-screen cursor-grab active:cursor-grabbing">
      <PersistentLidarStage
        stateRef={stageStateRef}
        onSelectActor={setSelectedActorId}
        onCursorWorldUpdate={handleCursorWorld}
        onFrameTick={setFrame}
      />

      <CursorTelemetry coordsRef={cursorCoordsRef} />

      <TopChrome
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'paper' ? 'lab' : 'paper'))}
        activeChapter={activeChapter}
        onJumpChapter={handleJumpChapter}
      />

      <main className="relative z-10">
        <HeroChapter
          autoLabelOn={autoLabelOn}
          onToggleAutoLabel={handleToggleAutoLabel}
          explodeZ={explodeZ}
          onToggleExplodeZ={() => setExplodeZ((e) => !e)}
          isPlaying={isPlaying}
          onTogglePlay={() => setIsPlaying((p) => !p)}
          frame={frame}
          onScrubFrame={handleScrubFrame}
          onScrollNext={() => handleJumpChapter('ch-global')}
        />

        <GlobalMapChapter
          stackFrames={globalStackFrames}
          onChangeStackFrames={setGlobalStackFrames}
          showTraj={globalShowTraj}
          onToggleTraj={() => setGlobalShowTraj((v) => !v)}
          showCheckId={globalShowCheckId}
          onToggleCheckId={() => setGlobalShowCheckId((v) => !v)}
          checkIdMerged={checkIdMerged}
          onToggleMerge={() => setCheckIdMerged((v) => !v)}
        />

        <MultiFrameChapter theme={theme} />

        <BestViewChapter
          selectedActorId={selectedActorId}
          frame={frame}
          onSelectActor={setSelectedActorId}
        />

        <AutoQcChapter
          activeQcIssue={activeQcIssue}
          onSelectQc={(id) => {
            setActiveQcIssue(id);
            const targetFrame = QC_METADATA[id].frame;
            setFrame(targetFrame);
            stageStateRef.current.frame = targetFrame;
          }}
          fixedIssues={fixedIssues}
          onToggleFix={handleToggleFix}
          surgicalUndone={surgicalUndone}
          onToggleUndo={() => setSurgicalUndone((u) => !u)}
        />

        <MetricsDeployChapter />
      </main>
    </div>
  );
}

export default App;
