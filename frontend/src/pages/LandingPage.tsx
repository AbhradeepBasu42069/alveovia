import { Link } from "react-router-dom";
import { motion, useScroll, useTransform } from "framer-motion";
import { useRef } from "react";
import CursorTrail from "../components/CursorTrail";
import HeroLungSketch from "../components/HeroLungSketch";
import SystemFlowchart from "../components/SystemFlowchart";

const STEPS = [
  { n: "01", title: "Sign in", desc: "Create your profile with health phenotype and fitness level." },
  { n: "02", title: "Draw route", desc: "Search source/destination or click waypoints — roads snap automatically." },
  { n: "03", title: "Simulate", desc: "Physics engine computes PM2.5 deposition along your exact path." },
  { n: "04", title: "Analyse", desc: "RRI, Lung Twin anatomy, attribution, and 3–5 day CSGK outlook." },
];

export default function LandingPage() {
  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const skew = useTransform(scrollYProgress, [0, 1], [0, 3]);

  return (
    <div ref={ref} className="min-h-screen bg-[#f7f4ef] text-[#0a0a0a] overflow-x-hidden">
      <CursorTrail />

      <header className="fixed top-0 left-0 right-0 z-50 flex items-center justify-between px-6 py-4 bg-[#f7f4ef]/90 backdrop-blur-sm hairline-b">
        <span className="font-display font-bold text-lg tracking-tighter">ALVEOVIA</span>
        <nav className="flex gap-6 text-sm">
          <Link to="/docs" className="hover:underline">Documentation</Link>
          <Link to="/login" className="hairline px-4 py-1.5 hover:bg-[#0a0a0a] hover:text-white transition-colors">Enter</Link>
        </nav>
      </header>

      <section className="pt-28 pb-16 px-6 max-w-7xl mx-auto">
        <div className="grid lg:grid-cols-2 gap-10 lg:gap-16 items-start">
          <div className="min-w-0 relative z-10">
            <motion.h1
              style={{ skewY: skew }}
              className="font-display text-[clamp(2.75rem,8vw,6.5rem)] font-extrabold leading-[0.95] tracking-tighter max-w-[14ch]"
            >
              YOUR <span className="text-[#e85d04]">LUNGS</span>
              <br />
              <span className="italic font-normal">on the map</span>
            </motion.h1>
            <motion.p
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.2, duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
              className="mt-8 max-w-xl text-lg text-[#444] leading-relaxed"
            >
              ALVEOVIA fuses Open-Meteo pollution, OSM road physics, and an ICRP-66 digital lung twin
              to quantify your personal respiratory risk along any commute — not city-average AQI.
            </motion.p>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.4 }}
              className="mt-10 flex gap-4 flex-wrap"
            >
              <Link
                to="/login"
                className="inline-block bg-[#0a0a0a] text-white px-8 py-4 text-sm font-semibold tracking-wide hover:scale-[1.02] transition-transform"
                style={{ transitionTimingFunction: "cubic-bezier(0.22, 1, 0.36, 1)" }}
              >
                Start simulation →
              </Link>
              <Link to="/docs" className="inline-block hairline px-8 py-4 text-sm font-medium hover:bg-white transition-colors">
                How it works
              </Link>
            </motion.div>
          </div>
          <motion.div
            initial={{ opacity: 0, x: 24 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.25, duration: 0.7 }}
            className="hidden lg:flex justify-center lg:justify-end min-w-0 relative z-0 pt-2"
          >
            <HeroLungSketch />
          </motion.div>
        </div>
        {/* Mobile / tablet: lung below copy so it never intersects the headline */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.35 }}
          className="lg:hidden mt-12 flex justify-center"
        >
          <HeroLungSketch />
        </motion.div>
      </section>

      {/* Novelty block */}
      <section className="bg-[#0d3b3b] text-[#e8f0f0] py-20 px-6 -mx-0">
        <div className="max-w-7xl mx-auto">
          <p className="text-xs uppercase tracking-[0.3em] mb-4 opacity-70">Novelty</p>
          <h2 className="font-display text-4xl md:text-5xl font-bold tracking-tighter leading-none mb-10">
            What no AQI app does
          </h2>
          <div className="grid md:grid-cols-2 gap-8">
            {[
              "Route-integrated personal dosimetry — ICRP-66 deposition along your snapped OSRM path, not a city pin.",
              "Vehicle micro-environment physics — open auto, two-wheeler, and closed car each change inhaled dose.",
              "Exact mass-conserving attribution — every microgram traced to activity, source, and lung region.",
              "Pollution-aware route comparison — alternate geometry re-simulated for dose, not just distance.",
              "Digital twin state — acute + chronic burden with phenotype-adjusted RRI and multi-day forecast.",
            ].map((t) => (
              <motion.p
                key={t.slice(0, 20)}
                whileHover={{ x: 8 }}
                transition={{ type: "spring", stiffness: 300, damping: 20 }}
                className="text-sm leading-relaxed border-l border-[#4a7c7c] pl-4"
              >
                {t}
              </motion.p>
            ))}
          </div>
        </div>
      </section>

      {/* Steps */}
      <section className="py-20 px-6 max-w-7xl mx-auto">
        <h2 className="font-display text-3xl font-bold tracking-tighter mb-12">How to use</h2>
        <div className="grid md:grid-cols-4 gap-0 hairline">
          {STEPS.map((s, i) => (
            <motion.div
              key={s.n}
              whileHover={{ backgroundColor: "#fff" }}
              className="p-6 hairline-r last:border-r-0"
            >
              <p className="font-display text-4xl font-bold text-[#d4d0c8]">{s.n}</p>
              <p className="font-semibold mt-2">{s.title}</p>
              <p className="text-sm text-[#666] mt-2 leading-relaxed">{s.desc}</p>
            </motion.div>
          ))}
        </div>

        {/* Flowchart */}
        <div className="mt-16 panel p-8 overflow-x-auto bg-white">
          <p className="text-xs uppercase tracking-widest text-[#666] mb-6">System flow</p>
          <SystemFlowchart />
        </div>
      </section>

      <footer className="hairline-t py-8 px-6 text-center text-sm text-[#666]">
        <p className="font-semibold text-[#0a0a0a]">Abhradeep Basu — 23BCE0713</p>
        <p className="mt-1">ALVEOVIA · Digital Lung Twin</p>
      </footer>
    </div>
  );
}
