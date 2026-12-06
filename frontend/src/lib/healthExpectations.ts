import type { RouteSimulateResponse } from "../types/api";

export interface HealthExpectation {
  title: string;
  symptoms: string[];
  advice: string;
}

export function buildHealthExpectations(result: RouteSimulateResponse): HealthExpectation {
  const m = result.metrics;
  const rri = m.respiratory_risk_index;
  const lbi = m.lung_burden_index;
  const tripDep = m.deposited_today_ug;
  const infl = m.inflammation * 100;
  const mode = result.route.vehicle_label;

  const symptoms: string[] = [];
  let title = "Mostly comfortable commute";
  let advice = "Air along this route is unlikely to cause noticeable symptoms for a healthy person today.";

  if (rri < 30 && tripDep < 80) {
    symptoms.push("Little to no throat irritation expected");
    symptoms.push("Breathing should feel normal during and after the trip");
  } else if (rri < 55) {
    title = "Mild irritation possible";
    symptoms.push("Dry throat or mild cough, especially if you are mouth-breathing while " + mode.toLowerCase());
    symptoms.push("Slight eye sting near busy junctions or dusty stretches");
    symptoms.push("Shortness of breath only if you already have mild asthma or allergies");
    advice = "Carry water, avoid sprinting through orange map segments, and consider a slightly cleaner parallel road if you commute daily.";
  } else if (rri < 75) {
    title = "Noticeable respiratory stress likely";
    symptoms.push("Coughing or throat clearing during or after travel");
    symptoms.push("Chest tightness or wheezing if you have asthma, COPD, or smoke");
    symptoms.push("Headache or fatigue after long exposure in open air");
    symptoms.push("Stinging eyes and runny nose near high-traffic corridors");
    advice = "Sensitive groups should reduce time in traffic, use a cleaner route, or shift travel away from peak hours. Closed-vehicle modes reduce inhaled dose.";
  } else {
    title = "High discomfort — take precautions";
    symptoms.push("Persistent cough or wheezing during the trip");
    symptoms.push("Marked chest tightness for asthmatics and older adults");
    symptoms.push("Strong eye and nose irritation from PM and dust");
    symptoms.push("Fatigue and headache after arrival");
    advice = "This is not a medical emergency by itself, but repeated trips at this level increase inflammation. Prefer a lower-exposure alternative route or reschedule if possible.";
  }

  if (lbi > 50) {
    symptoms.push("Acute lung load is elevated — recovery may take several hours of clean indoor air");
  }
  if (infl > 80) {
    symptoms.push("Inflammatory response is active — consecutive bad-air days feel worse than a single trip");
  }
  if (m.chronic_burden_index >= 70) {
    symptoms.push("Retained deep-lung particle load is well above the benchmark of a healthy adult at India's annual standard — today's trip adds on top of years of local exposure");
  }

  return { title, symptoms: [...new Set(symptoms)], advice };
}
