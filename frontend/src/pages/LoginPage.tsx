import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import { useAppStore } from "../store/useAppStore";

export default function LoginPage() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const login = useAppStore((s) => s.login);
  const onboardingComplete = useAppStore((s) => s.onboardingComplete);
  const navigate = useNavigate();

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!email.trim()) return;
    login(email.trim());
    navigate(onboardingComplete ? "/app/route" : "/onboarding");
  };

  return (
    <div className="min-h-screen bg-[#f7f4ef] flex items-center justify-center px-6">
      <motion.div
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
        className="w-full max-w-md"
      >
        <Link to="/" className="font-display font-bold text-xl tracking-tighter">← ALVEOVIA</Link>
        <h1 className="font-display text-4xl font-bold tracking-tighter mt-8 leading-none">Sign in</h1>
        <p className="text-sm text-[#666] mt-2">Mock login — any email works for demo.</p>
        <form onSubmit={handleSubmit} className="mt-8 space-y-4">
          <div>
            <label className="text-xs uppercase tracking-widest text-[#666]">Email</label>
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full mt-1 px-4 py-3 hairline bg-white focus:outline-none focus:ring-1 focus:ring-[#0a0a0a]"
              placeholder="you@example.com"
              required
            />
          </div>
          <div>
            <label className="text-xs uppercase tracking-widest text-[#666]">Password</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full mt-1 px-4 py-3 hairline bg-white focus:outline-none focus:ring-1 focus:ring-[#0a0a0a]"
              placeholder="••••••••"
            />
          </div>
          <button
            type="submit"
            className="w-full bg-[#0a0a0a] text-white py-3 font-semibold hover:opacity-90 transition-opacity"
          >
            Continue
          </button>
        </form>
      </motion.div>
    </div>
  );
}
