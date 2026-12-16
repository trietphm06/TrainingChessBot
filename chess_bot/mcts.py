"""Monte Carlo Tree Search (PUCT) guided by the Policy-Value Network."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .encoding import NUM_ACTIONS, board_to_planes, legal_action_mask


@dataclass
class MCTSNode:
    prior: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    is_expanded: bool = False
    children: dict[int, MCTSNode] = field(default_factory=dict)
    action_to_move: dict[int, chess.Move] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTS:
    """AlphaZero-style PUCT search over python-chess boards."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cpu",
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
    ) -> None:
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon

    @torch.no_grad()
    def _evaluate(self, board: chess.Board) -> tuple[np.ndarray, float]:
        planes = board_to_planes(board)
        x = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        logits, value = self.model(x)
        mask, action_map = legal_action_mask(board)

        logits_1d = logits.squeeze(0).cpu()
        mask_t = torch.from_numpy(mask)
        logits_1d[~mask_t] = -1e9
        priors = F.softmax(logits_1d, dim=0).numpy()
        return priors, float(value.item()), action_map

    def _expand(self, node: MCTSNode, board: chess.Board) -> float:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            node.is_expanded = True
            if outcome.winner is None:
                return 0.0
            return 1.0 if outcome.winner == board.turn else -1.0

        priors, value, action_map = self._evaluate(board)
        node.action_to_move = action_map
        for action in action_map:
            node.children[action] = MCTSNode(prior=float(priors[action]))
        node.is_expanded = True
        return value

    def _add_dirichlet_noise(self, root: MCTSNode) -> None:
        actions = list(root.children.keys())
        if not actions:
            return
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(actions))
        eps = self.dirichlet_epsilon
        for action, n in zip(actions, noise):
            child = root.children[action]
            child.prior = (1.0 - eps) * child.prior + eps * float(n)

    def _select_child(self, node: MCTSNode) -> tuple[int, MCTSNode]:
        total_visits = sum(c.visit_count for c in node.children.values())
        sqrt_total = math.sqrt(total_visits + 1e-8)

        best_score = -float("inf")
        best_action = -1
        best_child: MCTSNode | None = None

        for action, child in node.children.items():
            # Prior exploration + Q-value from parent's perspective
            u = self.c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = child.q_value + u
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        assert best_child is not None
        return best_action, best_child

    def search(
        self,
        board: chess.Board,
        num_simulations: int = 64,
        temperature: float = 0.0,
        add_dirichlet: bool = False,
    ) -> dict[str, Any]:
        """Run MCTS from `board` and return selected move, pi vector, value, and top candidates."""
        self.model.eval()
        root = MCTSNode()
        root_value = self._expand(root, board)

        if not root.children:
            raise ValueError("MCTS.search called on a terminal board with no legal moves.")

        if add_dirichlet:
            self._add_dirichlet_noise(root)

        for _ in range(num_simulations):
            node = root
            sim_board = board.copy(stack=True)
            path: list[MCTSNode] = []

            while node.is_expanded and node.children:
                action, child = self._select_child(node)
                sim_board.push(node.action_to_move[action])
                path.append(child)
                node = child

            # Evaluate leaf node from leaf's turn perspective
            if not node.is_expanded:
                leaf_value = self._expand(node, sim_board)
            else:
                # Terminal node reached again
                outcome = sim_board.outcome(claim_draw=True)
                if outcome is None or outcome.winner is None:
                    leaf_value = 0.0
                else:
                    leaf_value = 1.0 if outcome.winner == sim_board.turn else -1.0

            # Backpropagate: each parent edge gets negated value of child's turn perspective
            v = -leaf_value
            for visited_node in reversed(path):
                visited_node.visit_count += 1
                visited_node.value_sum += v
                v = -v

        # Build visit-count policy distribution pi of shape (4672,)
        pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
        actions = list(root.children.keys())
        visits = np.array([root.children[a].visit_count for a in actions], dtype=np.float64)

        if visits.sum() == 0:
            probs = np.full(len(actions), 1.0 / len(actions), dtype=np.float64)
        elif temperature <= 1e-3:
            best_idx = int(np.argmax(visits))
            probs = np.zeros(len(actions), dtype=np.float64)
            probs[best_idx] = 1.0
        else:
            scaled = visits ** (1.0 / temperature)
            probs = scaled / scaled.sum()

        for a, p in zip(actions, probs):
            pi[a] = float(p)

        chosen_idx = int(np.random.choice(len(actions), p=probs))
        chosen_action = actions[chosen_idx]
        chosen_move = root.action_to_move[chosen_action]

        # Collect top candidates for UI visualization
        total_v = max(int(visits.sum()), 1)
        ranked = sorted(
            actions,
            key=lambda a: (root.children[a].visit_count, root.children[a].prior),
            reverse=True,
        )[:5]
        candidates = []
        for a in ranked:
            c = root.children[a]
            mv = root.action_to_move[a]
            candidates.append(
                {
                    "uci": mv.uci(),
                    "san": board.san(mv),
                    "visits": c.visit_count,
                    "visit_pct": round(100.0 * c.visit_count / total_v, 1),
                    "prior": round(c.prior, 4),
                    "q_value": round(c.q_value, 4),
                }
            )

        # Weighted root Q across children reflects search-refined board evaluation
        if visits.sum() > 0:
            refined_value = float(
                sum(root.children[a].visit_count * root.children[a].q_value for a in actions)
                / visits.sum()
            )
        else:
            refined_value = root_value

        return {
            "move": chosen_move,
            "action": chosen_action,
            "pi": pi,
            "value": refined_value,
            "raw_value": root_value,
            "candidates": candidates,
        }
