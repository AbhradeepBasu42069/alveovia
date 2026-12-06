import { Link } from "react-router-dom";
import { useAppStore } from "../store/useAppStore";
import AnatomicalLungTwin from "../components/AnatomicalLungTwin";
import { damageFor } from "../lib/phenotypeAnatomy";

const REGION_ORDER = [
  { key: "extrathoracic", label: "Extrathoracic (ET)" },
  { key: "bronchial", label: "Bronchial (BB)" },
  { key: "bronchiolar", label: "Bronchiolar (bb)" },
  { key: "alveolar", label: "Alveolar (AI)" },
] as const;

export default function LungTwinPage() {
  const { result, subject, phenotypes } = useAppStore();

  if (!result) {
    return (
      <div className="p-8 text-center bg-[#f7f4ef] h-full">
        <p className="text-[#666]">Run a simulation first to open the digital lung twin.</p>
        <Link to="/app/route" className="text-sm underline mt-2 inline-block">Build route</Link>
      </div>
    );
  }

  const regional = result.metrics.regional_burden_ug ?? {};
  const phenotypeLabel =
    phenotypes.find((p) => p.key === subject.phenotype)?.label ?? subject.phenotype;
  const damage = damageFor(subject.phenotype);
  const totalTrip = Object.values(regional).reduce((a, b) => a + b, 0);

  return (
    <div className="h-full overflow-y-auto bg-[#f7f4ef] p-6 max-w-5xl mx-auto">
      <h1 className="font-display text-3xl font-bold tracking-tighter">Lung Twin</h1>
      <p className="text-sm text-[#666] mt-1">
        Anatomical digital twin for <span className="text-[#0a0a0a] font-medium">{phenotypeLabel}</span>
        {" · "}this-trip deposition mapped onto ICRP-66 regions (µg).
      </p>

      <div className="panel p-5 mt-6 bg-white">
        <p className="text-xs uppercase tracking-widest text-[#666] mb-3">Understanding this digital twin</p>
        <div className="space-y-3 text-sm text-[#333] leading-relaxed">
          <p>
            This page is your <strong className="text-[#0a0a0a]">personalised anatomical twin</strong> for the
            commute you just simulated. The figure shows the <strong className="text-[#0a0a0a]">pulmonary
            tree</strong> — trachea, main bronchi, bronchial branching, and five lobes. Extrathoracic (ET)
            dose is marked at the superior airway / tracheal inlet. It is not a clinical CT or a diagnosis.
          </p>
          <p>
            <strong className="text-[#0a0a0a]">Coloured hotspots</strong> show where this trip&apos;s PM2.5
            deposited according to the ICRP-66 model already run in the engine: extrathoracic (throat /
            upper airway), bronchial, bronchiolar, and alveolar (deep lung / lobe parenchyma). Brighter /
            warmer colours mean a larger share of the trip dose in that region.
          </p>
          <p>
            <strong className="text-[#0a0a0a]">Dashed maroon rings</strong> mark literature-typical sites that
            are already stressed for your selected phenotype (for example upper-lobe emphasis in COPD /
            smoking, or airway walls in asthma). Those rings are chronic pattern overlays — they do not
            change the microgram numbers from today&apos;s route.
          </p>
          <p>
            Use this view together with Results: Results gives indices and attribution; Lung Twin shows
            <em> where </em> the same deposited mass sits in the airway tree.
          </p>
        </div>
      </div>

      <div className="grid md:grid-cols-5 gap-4 mt-6">
        <div className="md:col-span-3 panel p-3 bg-white">
          <AnatomicalLungTwin
            phenotype={subject.phenotype}
            regionalUg={regional}
            riskIndex={result.metrics.respiratory_risk_index}
          />
        </div>

        <div className="md:col-span-2 space-y-4">
          <div className="panel p-4 bg-white">
            <p className="text-xs uppercase tracking-widest text-[#666] mb-3">This trip · regional dose</p>
            <ul className="space-y-2">
              {REGION_ORDER.map(({ key, label }) => {
                const ug = regional[key] ?? 0;
                const share = totalTrip > 0 ? (ug / totalTrip) * 100 : 0;
                return (
                  <li key={key} className="flex items-baseline justify-between gap-2 text-sm">
                    <span className="text-[#333]">{label}</span>
                    <span className="font-medium tabular-nums text-[#0a0a0a]">
                      {ug.toFixed(2)} µg
                      <span className="text-[10px] text-[#999] ml-1">({share.toFixed(0)}%)</span>
                    </span>
                  </li>
                );
              })}
            </ul>
            <p className="text-[11px] text-[#999] mt-3 hairline-t pt-3">
              Total deposited this trip: <strong className="text-[#0a0a0a]">{totalTrip.toFixed(2)} µg</strong>
            </p>
          </div>

          <div className="panel p-4 bg-white">
            <p className="text-xs uppercase tracking-widest text-[#666] mb-2">Phenotype pattern</p>
            <p className="text-sm text-[#333] leading-relaxed">{damage.note}</p>
            {damage.zones.length > 0 && (
              <p className="text-[11px] text-[#999] mt-2">
                Highlighted zones: {damage.zones.join(", ").toUpperCase()}
              </p>
            )}
          </div>

          <div className="panel p-4 bg-white">
            <p className="text-xs uppercase tracking-widest text-[#666] mb-3">Legend</p>
            <div className="space-y-2 text-[11px] text-[#444]">
              <div className="flex items-center gap-2">
                <span className="w-4 h-4 rounded-full border border-dashed border-red-800 bg-red-900/40" />
                Chronic phenotype-damaged / sensitive site
              </div>
              <div className="flex items-center gap-2">
                <span className="w-4 h-4 rounded-full" style={{ background: "rgba(13,148,136,0.7)" }} />
                Lower trip deposition hotspot
              </div>
              <div className="flex items-center gap-2">
                <span className="w-4 h-4 rounded-full" style={{ background: "rgba(217,119,6,0.75)" }} />
                Moderate trip deposition hotspot
              </div>
              <div className="flex items-center gap-2">
                <span className="w-4 h-4 rounded-full" style={{ background: "rgba(220,38,38,0.8)" }} />
                Higher trip deposition hotspot (relative)
              </div>
            </div>
            <p className="text-[10px] text-[#999] mt-3 leading-relaxed">
              Not a medical diagnosis. Hotspot size scales with relative µg share for this commute
              (higher dose → larger radius). Large dashed maroon discs mark phenotype-sensitive sites only.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
