import { useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { useAppStore } from "../store/useAppStore";
import { getPhenotypes, getVehicleModes } from "../api/client";

export default function OnboardingPage() {
  const navigate = useNavigate();
  const {
    subject, setSubject, vehicle, setVehicle,
    phenotypes, vehicleModes, setPhenotypes, setVehicleModes, completeOnboarding,
  } = useAppStore();

  useEffect(() => {
    getPhenotypes().then(setPhenotypes).catch(() => {});
    getVehicleModes().then(setVehicleModes).catch(() => {});
  }, [setPhenotypes, setVehicleModes]);

  return (
    <div className="min-h-screen bg-[#f7f4ef] px-6 py-12 max-w-2xl mx-auto">
      <h1 className="font-display text-4xl font-bold tracking-tighter leading-none">Your health profile</h1>
      <p className="text-sm text-[#666] mt-2">Used to personalise deposition, ventilation, and risk indices.</p>

      <div className="mt-10 space-y-6 panel p-6">
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="text-xs uppercase tracking-widest text-[#666]">Age</label>
            <input type="number" value={subject.age_years}
              onChange={(e) => setSubject({ age_years: +e.target.value })}
              className="w-full mt-1 px-3 py-2 hairline bg-white" />
          </div>
          <div>
            <label className="text-xs uppercase tracking-widest text-[#666]">Weight (kg)</label>
            <input type="number" value={subject.weight_kg}
              onChange={(e) => setSubject({ weight_kg: +e.target.value })}
              className="w-full mt-1 px-3 py-2 hairline bg-white" />
          </div>
        </div>
        <div>
          <label className="text-xs uppercase tracking-widest text-[#666]">Gender</label>
          <select value={subject.sex} onChange={(e) => setSubject({ sex: e.target.value })}
            className="w-full mt-1 px-3 py-2 hairline bg-white">
            <option value="male">Male</option>
            <option value="female">Female</option>
          </select>
        </div>
        <div>
          <label className="text-xs uppercase tracking-widest text-[#666]">Phenotype</label>
          <select value={subject.phenotype} onChange={(e) => setSubject({ phenotype: e.target.value })}
            className="w-full mt-1 px-3 py-2 hairline bg-white">
            {phenotypes.map((p) => (
              <option key={p.key} value={p.key}>{p.label}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="text-xs uppercase tracking-widest text-[#666]">Default vehicle</label>
          <select value={vehicle} onChange={(e) => setVehicle(e.target.value)}
            className="w-full mt-1 px-3 py-2 hairline bg-white">
            {vehicleModes.map((v) => (
              <option key={v.key} value={v.key}>{v.label}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="text-xs uppercase tracking-widest text-[#666]">Fitness (0–1)</label>
          <input type="range" min={0} max={1} step={0.1} value={subject.fitness}
            onChange={(e) => setSubject({ fitness: +e.target.value })}
            className="w-full mt-2" />
        </div>
        <p className="text-[11px] text-[#999] hairline-t pt-4">
          Family emergency contacts — coming soon.
        </p>
        <button
          type="button"
          onClick={() => { completeOnboarding(); navigate("/app/route"); }}
          className="w-full bg-[#0a0a0a] text-white py-3 font-semibold"
        >
          Save & build route →
        </button>
      </div>
    </div>
  );
}
