import copy
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from .rl_budget import LayerTotals, RLBudget, project_budget_to_global_ratio


@dataclass
class RLSearchConfig:  # 这个地方设置了相关的超参数
    """
    Local copy of RLSearchConfig (kept intentionally lightweight so this module can be
    imported without torch_pruning / diffusers installed).

    You can also pass lib.rl_obsdiff_structured.RLSearchConfig to RLStructuredOBSPruner;
    the agent only reads these attributes (duck-typing).
    """

    # RLPruner-style hyperparameters
    iters: int = 10  # 迭代步数的超参数
    sample_num: int = 10 #
    step_length: float = 0.1
    noise_var: float = 0.04
    probability_lower_bound: float = 1e-5
    greedy_epsilon: float = 0.4
    ppo_enable: bool = True
    ppo_clip: float = 0.25

    # Optional evaluation fields (used by some callers; not required by this class itself)
    eval_num_prompts: int = 4
    eval_num_inference_steps: int = 10
    eval_guidance_scale: float = 7.0
    imagereward_model: str = "ImageReward-v1.0"
    eval_seed: int = 0


@dataclass(frozen=True)
class ScoreCurves:  # 这个表明分开三条线，包括这一层中裁剪头的分数，以及ffn中的裁剪分数（但是为什么是曲线）
    # Each curve is a prefix-sum array of length (total+1): curve[k] is the predicted cost
    # when pruning exactly k heads/neuron-columns in that layer.
    attn: List[np.ndarray]       # 表示“在第 i 层剪掉 p 个 head”的累计代价
    ffn_img: List[np.ndarray]
    ffn_ctx: List[np.ndarray]


@dataclass(frozen=True)
class ScoreRankings:  # 打分的排序
    # Sorted indices (ascending cost) for pruning decisions.
    # attn entries are HEAD indices (0..heads-1). ffn entries are COLUMN indices (0..in_features-1).
    attn: List[np.ndarray]
    ffn_img: List[np.ndarray]
    ffn_ctx: List[np.ndarray]


@dataclass
class ReplayEntry:   # 三元组动作存储
    """
    One RL "experience" entry, analogous to RLPruner-CNN's ReplayBuffer row:
      - q_value: scalar value of taking action pd_action from current state
      - pd_action: sampled action (continuous PD, length = 3*L)
      - budget: discrete structured pruning decision derived from the action
    """

    q_value: float
    pd_action: torch.Tensor
    budget: RLBudget


class RLStructuredOBSPruner:
    """
    RLPruner-style agent for OBS-Diff structured pruning.

    What this class covers (as you requested):
      - Hyperparameters: via RLSearchConfig (+ target_global_sparsity/headsize/pd init)
      - Importance (OBS-style): via collect_obs_score_curves_structured() -> rankings/curves
      - PD -> per-part prune quantities: action_pd_to_budget() + budget_to_pruned_counts()
      - RL action storage/selection/update: replay buffer + epsilon-greedy + PPO-style clipped update
      - Value estimation: default Q = -OBS predicted cost (curves); can inject custom eval_fn
      - Pruning + dependency handling: apply_budget_structured_by_rankings()
      - Safety: pruning candidates are applied to a copied "parent" model/pipeline

    Notes:
      - This agent operates on a 3*L "group" space:
          [attn_heads_layer0..L-1, ffn_img_layer0..L-1, ffn_ctx_layer0..L-1]
      - The PD is a *preference* distribution: larger PD entries mean "prune more here".
        We map it to per-layer keep counts, then project to an exact global sparsity ratio
        using project_budget_to_global_ratio().
    """

    def __init__(
        self,
        cfg: RLSearchConfig,  
        totals: LayerTotals,
        target_global_sparsity: float,
        *,
        headsize: int = 64,
        pd_init: str = "weights",
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = cfg   # 关于超参数的设置
        self.totals = totals  # 模型中层的各种信息
        self.target_global_sparsity = float(target_global_sparsity)
        self.headsize = int(headsize)
        self.device = device or torch.device("cpu")

        self.L = len(totals.total_heads)
        self.G = 3 * self.L

        self.pd = self._init_pd(pd_init=pd_init)
        self.replay: List[ReplayEntry] = []

    # -------------------------
    # Initialization / PD utils
    # -------------------------
    def _init_pd(self, pd_init: str) -> torch.Tensor:  # 初始化开始的裁剪分布
        if pd_init not in ("uniform", "weights"):
            raise ValueError(f"pd_init must be 'uniform' or 'weights', got {pd_init}")

        if pd_init == "uniform":
            pd = torch.ones((self.G,), device=self.device, dtype=torch.float32) / float(self.G)
            return pd

        # weights: allocate more pruning "attention" to bigger parameter groups
        w = np.array(self.totals.w_attn + self.totals.w_ffn_img + self.totals.w_ffn_ctx, dtype=np.float64)
        if np.all(w == 0):
            pd = torch.ones((self.G,), device=self.device, dtype=torch.float32) / float(self.G)
        else:
            pd = torch.tensor(w / w.sum(), device=self.device, dtype=torch.float32)
            pd = torch.clamp(pd, min=self.cfg.probability_lower_bound)
            pd = pd / torch.sum(pd)
        return pd

    def reset(self, *, pd_init: str = "weights") -> None:
        self.pd = self._init_pd(pd_init=pd_init)
        self.replay.clear()

    def sample_action(self) -> torch.Tensor:  # 生成动作，有一个点要注意的是动作变化幅度最小幅度应当在转化成为budge时体现出
        """
        Sample a noised PD action (continuous), like RLPruner's prune_architecture().
        """
        noise = torch.randn(self.G, device=self.device) * float(self.cfg.noise_var) * torch.rand(1, device=self.device).item()
        action = self.pd + noise
        action = torch.clamp(action, min=float(self.cfg.probability_lower_bound))
        action = action / torch.sum(action)
        return action

    def _pd_update_ppo(self, optimal_pd: torch.Tensor) -> torch.Tensor:  # ppo更新动作
        """
        Follow RLPruner update:
          pd <- pd + step_length*(optimal - pd), clamp, (optional PPO clip), renorm.
        """
        P_lb = float(self.cfg.probability_lower_bound)
        original = self.pd

        updated = original + float(self.cfg.step_length) * (optimal_pd - original)
        updated = torch.clamp(updated, min=P_lb)
        updated = updated / torch.sum(updated)

        if bool(self.cfg.ppo_enable):
            o = original.clone()
            o[o == 0] = 1e-6
            ratio = updated / o
            updated = torch.clamp(ratio, 1.0 - float(self.cfg.ppo_clip), 1.0 + float(self.cfg.ppo_clip)) * o
            updated = torch.clamp(updated, min=P_lb)
            updated = updated / torch.sum(updated)

        self.pd = updated
        return updated

    # -------------------------
    # PD -> budget / prune counts
    # -------------------------
    def action_pd_to_budget(self, action_pd: torch.Tensor) -> Tuple[RLBudget, float]:
        """
        Convert action PD to a discrete structured budget, then project it to match the exact
        OBS-style global sparsity ratio.

        Returns:
          projected_budget, achieved_global_sparsity
        """
        if action_pd.numel() != self.G:
            raise ValueError(f"action_pd length mismatch: expected {self.G}, got {int(action_pd.numel())}")
        # total heads  is list[]代表每一层的量
        totals_u = self.totals.total_heads + self.totals.total_ffn_img + self.totals.total_ffn_ctx  # 相当于把列表合并
        keeps_u0: List[int] = []
        for pj, t in zip(action_pd.tolist(), totals_u):
            t = int(t)
            if t <= 0:
                keeps_u0.append(0)
                continue
            # Treat PD as "prune preference"; later we project to the exact global target.
            keep = int(round(float(t) * (1.0 - float(pj)))) # 先转化为float再转化为int
            keep = max(1, min(int(t), keep))
            keeps_u0.append(keep)

        budget0 = RLBudget(
            keep_heads=keeps_u0[: self.L],
            keep_ffn_img=keeps_u0[self.L : 2 * self.L],
            keep_ffn_ctx=keeps_u0[2 * self.L : 3 * self.L],
        )
        projected_budget, achieved = project_budget_to_global_ratio(
            budget0, self.totals, target_ratio=float(self.target_global_sparsity)
        )
        return projected_budget, float(achieved)

    def budget_to_pruned_counts(self, budget: RLBudget) -> Tuple[List[int], List[int], List[int]]:
        """
        Convert keep-count budget to prune-count lists:
          pruned = total - keep
        """
        pr_attn: List[int] = []
        pr_ffn_img: List[int] = []
        pr_ffn_ctx: List[int] = []
        for k, t in zip(budget.keep_heads, self.totals.total_heads):
            pr_attn.append(max(0, int(t) - int(k)))
        for k, t in zip(budget.keep_ffn_img, self.totals.total_ffn_img):
            pr_ffn_img.append(max(0, int(t) - int(k)))
        for k, t in zip(budget.keep_ffn_ctx, self.totals.total_ffn_ctx):
            pr_ffn_ctx.append(max(0, int(t) - int(k)))
        return pr_attn, pr_ffn_img, pr_ffn_ctx

    # -------------------------
    # Replay buffer / selection
    # -------------------------
    def push_replay(self, q_value: float, action_pd: torch.Tensor, budget: RLBudget) -> None:
        self.replay.append(ReplayEntry(q_value=float(q_value), pd_action=action_pd.detach().clone(), budget=budget))
        self.replay.sort(key=lambda e: e.q_value, reverse=True)
        if len(self.replay) > int(self.cfg.sample_num):
            self.replay = self.replay[: int(self.cfg.sample_num)]

    def best_entry(self) -> ReplayEntry:
        if not self.replay:
            raise RuntimeError("Replay buffer is empty; run sampling first.")
        return self.replay[0]

    def select_final_entry(self) -> ReplayEntry:
        """
        Epsilon-greedy selection, like RLPruner's get_optimal_compressed_model().
        """
        n = len(self.replay)
        if n <= 1:
            return self.best_entry()
        if torch.rand(1).item() < float(self.cfg.greedy_epsilon): # 这个是探索分支，通过随机数选择是否进入这个分支
            idx = int(torch.randint(0, n, (1,)).item())
            return self.replay[idx]
        return self.best_entry()

    # -------------------------
    # Q / value estimation
    # -------------------------
    def q_from_obs_curves(self, budget: RLBudget, curves: ScoreCurves) -> float:
        """
        Default value estimator:
          Q = - predicted OBS pruning cost (smaller cost => higher Q)
        """
        cost = 0.0
        for i, (k, t) in enumerate(zip(budget.keep_heads, self.totals.total_heads)):
            pruned = int(int(t) - int(k))
            cost += float(curves.attn[i][pruned])
        for i, (k, t) in enumerate(zip(budget.keep_ffn_img, self.totals.total_ffn_img)):
            pruned = int(int(t) - int(k))
            cost += float(curves.ffn_img[i][pruned])
        for i, (k, t) in enumerate(zip(budget.keep_ffn_ctx, self.totals.total_ffn_ctx)):
            pruned = int(int(t) - int(k))
            cost += float(curves.ffn_ctx[i][pruned])
        return -float(cost)

    @staticmethod
    def _load_imagereward_model(model_name: str):
        """
        Lazy import to avoid requiring ImageReward for users who only do offline OBS-curve search.
        """
        try:
            import ImageReward as RM  # type: ignore
        except Exception as e:
            raise ImportError(
                "ImageReward is not installed. Install it in your environment and retry. "
                "Example: pip install ImageReward"
            ) from e
        return RM.load(model_name)  # 这个返回传入下个函数中的rm_model

    @torch.no_grad()
    def q_from_imagereward(
        self,
        pipe,
        rm_model,
        prompts: List[str],
        *,
        height: int,
        width: int,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> float:
        """
        Q-value estimator based on ImageReward.

        Returns:
          Mean ImageReward score over prompts (higher is better).
        """
        steps = int(num_inference_steps if num_inference_steps is not None else self.cfg.eval_num_inference_steps)
        gs = float(guidance_scale if guidance_scale is not None else self.cfg.eval_guidance_scale)
        sd = int(seed if seed is not None else self.cfg.eval_seed)

        gen_device = "cuda" if torch.cuda.is_available() else "cpu"
        images = pipe(
            prompt=prompts,
            height=int(height),
            width=int(width),
            num_inference_steps=steps,
            guidance_scale=gs,
            generator=torch.Generator(gen_device).manual_seed(sd),
        ).images

        # RM.score supports list inputs in common ImageReward releases. Fall back to per-item if not.
        try:
            scores = [rm_model.score(p, img) for p, img in zip(prompts, images)]
            reward = sum(scores) / len(scores)
            # if isinstance(scores, (list, tuple, np.ndarray)):
            #     return float(np.mean(scores))
            # return float(scores)
            return reward
        except Exception:
            # vals = []
            # for p, im in zip(prompts, images):
            #     vals.append(float(rm_model.score(p, im)))
            reward = 0.0 
            print(f'reward value ')
            return float(reward)

    # -------------------------
    # Candidate pruning (copy parent first) # 通过在其他文件中的函数进行裁剪
    # -------------------------
    def prune_copy_by_rankings(
        self,
        parent_pipe,
        args,
        rankings: ScoreRankings,
        budget: RLBudget,
        *,
        copy_fn: Optional[Callable[[object], object]] = None,
    ):
        """
        Create a candidate by copying parent_pipe, then apply structured pruning in-place
        using precomputed rankings (fast, no OBS compensation).
        """
        if copy_fn is None:
            copy_fn = copy.deepcopy
        cand = copy_fn(parent_pipe)
        # Import here so users can still import this module for offline PD/budget search
        # without having torch_pruning installed.
        from .rl_obsdiff_structured import apply_budget_structured_by_rankings

        apply_budget_structured_by_rankings(cand, args, rankings, budget, headsize=self.headsize)
        return cand

    # -------------------------
    # End-to-end search loops
    # 在不真正剪模型、不跑推理的情况下，用预先计算好的 OBS 代价曲线（curves）作为环境，做一轮 RLPruner 风格的“采样-评估-更新”搜索，找到一个最优的结构化裁剪预算 RLBudget。
    # -------------------------
    def search_with_obs_curves(self, curves: ScoreCurves) -> Tuple[RLBudget, float]:
        """
        Purely offline RL search where Q is computed from static OBS curves (fast; no model pruning needed).
        """
        self.replay.clear()
        for _it in range(int(self.cfg.iters)):
            for _s in range(int(self.cfg.sample_num)):
                action = self.sample_action()
                budget, _achieved = self.action_pd_to_budget(action)
                q = self.q_from_obs_curves(budget, curves)
                self.push_replay(q, action, budget)
            optimal = self.best_entry().pd_action
            self._pd_update_ppo(optimal)

        best = self.select_final_entry()
        return best.budget, float(best.q_value)

    def search_with_eval(
        self,
        parent_pipe,
        args,
        rankings: ScoreRankings,
        eval_fn: Callable[[object, RLBudget], float],
        *,
        copy_fn: Optional[Callable[[object], object]] = None,
    ) -> Tuple[RLBudget, float]:
        """
        RL search where each sampled action is evaluated by actually pruning a candidate model/pipeline,
        then scoring it with eval_fn.

        eval_fn signature:
          q = eval_fn(candidate_pipe, budget)
        """
        self.replay.clear()
        for _it in range(int(self.cfg.iters)):
            for _s in range(int(self.cfg.sample_num)):
                action = self.sample_action()
                budget, _achieved = self.action_pd_to_budget(action)
                cand = self.prune_copy_by_rankings(
                    parent_pipe, args, rankings, budget, copy_fn=copy_fn
                )
                q = float(eval_fn(cand, budget))
                self.push_replay(q, action, budget)
            optimal = self.best_entry().pd_action
            self._pd_update_ppo(optimal)

        best = self.select_final_entry()
        return best.budget, float(best.q_value)

    def search_with_imagereward(
        self,
        parent_pipe,
        args,
        rankings: ScoreRankings,
        *,
        copy_fn: Optional[Callable[[object], object]] = None,
        prompts: Optional[List[str]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> Tuple[RLBudget, float]:
        """
        RL search where Q-value is ImageReward score of images generated by a pruned candidate.

        Important:
          - This is slow. Keep cfg.sample_num / cfg.iters / cfg.eval_num_prompts small.
          - For diffusers pipelines, Python deepcopy may not work well; prefer passing copy_fn that
            returns a fresh pipeline loaded from disk.
        """
        if prompts is None:
            from .dataloader import get_loaders

            prompts = get_loaders(args.dataset, num_samples=int(self.cfg.eval_num_prompts))
        if not prompts:
            raise RuntimeError("No evaluation prompts loaded; check args.dataset and data paths.")

        h = int(height if height is not None else getattr(args, "height"))
        w = int(width if width is not None else getattr(args, "width"))

        rm_model = self._load_imagereward_model(str(self.cfg.imagereward_model))

        def _eval_fn(cand, _budget: RLBudget) -> float:
            return float(
                self.q_from_imagereward(
                    cand,
                    rm_model,
                    prompts,
                    height=h,
                    width=w,
                    num_inference_steps=int(self.cfg.eval_num_inference_steps),
                    guidance_scale=float(self.cfg.eval_guidance_scale),
                    seed=int(self.cfg.eval_seed),
                )
            )

        return self.search_with_eval(parent_pipe, args, rankings, eval_fn=_eval_fn, copy_fn=copy_fn)

    # -------------------------
    # OBS importance collection (one-shot calibration)
    # 搜集裁剪的关键信息
    # -------------------------
    @staticmethod
    def collect_importance_obs_structured(
        args,
        pipe,
        target_modules: List[str],
        timestep_weight: np.ndarray,
        *,
        headsize: int = 64,
    ) -> Tuple[LayerTotals, ScoreCurves, ScoreRankings]:
        """
        Wrapper for OBS-style importance collection used by this RL agent.
        """
        # Import here so this module stays lightweight for users who only need
        # the RL PD/budget logic (and don't have diffusion deps installed).
        from .rl_obsdiff_structured import collect_obs_score_curves_structured

        totals, curves, rankings = collect_obs_score_curves_structured(
            args, pipe, target_modules, timestep_weight, headsize=headsize
        )
        # Return types are structurally compatible with our local dataclasses.
        return totals, curves, rankings
