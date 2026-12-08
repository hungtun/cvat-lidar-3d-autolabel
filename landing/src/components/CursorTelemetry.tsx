import React, { useEffect, useRef } from 'react';

interface CursorTelemetryProps {
  coordsRef: React.MutableRefObject<{ x: number; y: number; z: number; dist: number; visible: boolean }>;
}

/**
 * Featherlight optical coordinate reticle riding gently beside the pointer
 * on desktop — updates DOM transform directly (zero React re-renders).
 */
export const CursorTelemetry: React.FC<CursorTelemetryProps> = ({ coordsRef }) => {
  const elRef = useRef<HTMLDivElement>(null);
  const textRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    // Only on fine pointers (desktop)
    if (!window.matchMedia('(pointer: fine)').matches) return;
    let tx = -200;
    let ty = -200;
    let cx = -200;
    let cy = -200;
    let overInteractive = false;
    let raf = 0;

    const onMove = (e: PointerEvent) => {
      tx = e.clientX;
      ty = e.clientY;
      const target = e.target as HTMLElement | null;
      overInteractive = Boolean(target && target.closest('[data-interactive="true"]'));
    };

    const onLeave = () => {
      tx = -200;
      ty = -200;
    };

    const tick = () => {
      cx += (tx - cx) * 0.24;
      cy += (ty - cy) * 0.24;
      const el = elRef.current;
      const txt = textRef.current;
      const c = coordsRef.current;
      if (el && txt) {
        const show = c.visible && !overInteractive && tx > 0;
        el.style.opacity = show ? '0.78' : '0';
        el.style.transform = `translate3d(${cx + 16}px, ${cy + 14}px, 0)`;
        if (show) {
          const sx = (c.x >= 0 ? '+' : '') + c.x.toFixed(1);
          const sy = (c.y >= 0 ? '+' : '') + c.y.toFixed(1);
          txt.textContent = `${sx}, ${sy} · ${c.dist.toFixed(0)}m`;
        }
      }
      raf = requestAnimationFrame(tick);
    };

    window.addEventListener('pointermove', onMove, { passive: true });
    document.addEventListener('pointerleave', onLeave);
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('pointermove', onMove);
      document.removeEventListener('pointerleave', onLeave);
    };
  }, [coordsRef]);

  return (
    <div
      ref={elRef}
      style={{ opacity: 0, willChange: 'transform, opacity' }}
      className="pointer-events-none fixed top-0 left-0 z-30 hidden transition-opacity duration-200 md:flex items-center gap-1.5"
    >
      <span className="h-1.5 w-1.5 rounded-full bg-[var(--signal)]" />
      <span
        ref={textRef}
        className="font-mono-tech text-[10.5px] font-medium tracking-[0.04em] text-[var(--ink)]"
      />
    </div>
  );
};
