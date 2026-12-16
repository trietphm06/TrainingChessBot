"""Batched Monte Carlo Tree Search (PUCT) guided by the Policy-Value Network."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .coach import tactical_leaf_eval, tactical_move_priors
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
    """AlphaZero-style batched PUCT search over python-chess boards."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cpu",
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        eval_batch_size: int = 8,
        tactical_weight: float = 0.0,
    ) -> None:
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.eval_batch_size = max(1, eval_batch_size)
        self.tactical_weight = min(max(float(tactical_weight), 0.0), 0.6)

    @torch.inference_mode()
    def _evaluate_batch(
        self, boards: list[chess.Board]
    ) -> list[tuple[np.ndarray, float, dict[int, chess.Move]]]:
        planes_batch = np.stack([board_to_planes(b) for b in boards])
        x = torch.from_numpy(planes_batch).to(self.device)
        logits, values = self.model(x)
        logits_cpu = logits.cpu()
        values_cpu = values.squeeze(-1).cpu().tolist()
        if not isinstance(values_cpu, list):
            values_cpu = [float(values_cpu)]

        results: list[tuple[np.ndarray, float, dict[int, chess.Move]]] = []
        w_tac = self.tactical_weight
        for idx, b in enumerate(boards):
            mask, action_map = legal_action_mask(b)
            row = logits_cpu[idx].clone()
            row[~torch.from_numpy(mask)] = -1e9
            priors = F.softmax(row, dim=0).numpy()
            val = float(values_cpu[idx])
            if w_tac > 0.0:
                tac_priors = tactical_move_priors(b, action_map)
                priors = (1.0 - w_tac * 0.65) * priors + (w_tac * 0.65) * tac_priors
                tac_val = tactical_leaf_eval(b)
                val = (1.0 - w_tac) * val + w_tac * tac_val
            results.append((priors, val, action_map))
        return results

    @staticmethod
    def _terminal_value(board: chess.Board, check_claim_draw: bool = False) -> float | None:
        outcome = board.outcome(claim_draw=check_claim_draw)
        if outcome is None:
            return None
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0

    @staticmethod
    def _populate_node(
        node: MCTSNode,
        priors: np.ndarray,
        action_map: dict[int, chess.Move],
    ) -> None:
        node.action_to_move = action_map
        for action in action_map:
            node.children[action] = MCTSNode(prior=float(priors[action]))
        node.is_expanded = True

    @staticmethod
    def _backpropagate(path: list[MCTSNode], leaf_value: float) -> None:
        v = -leaf_value
        for visited_node in reversed(path):
            visited_node.visit_count += 1
            visited_node.value_sum += v
            v = -v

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
            u = self.c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = child.q_value + u
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        assert best_child is not None
        return best_action, best_child

    @staticmethod
    def advance_root(root: MCTSNode | None, move: chess.Move) -> MCTSNode | None:
        """Reuse an already-expanded child subtree after `move` is played."""
        if root is None or not root.is_expanded:
            return None
        for action, mv in root.action_to_move.items():
            if mv == move:
                child = root.children.get(action)
                if child is not None and child.is_expanded and child.children:
                    return child
                return None
        return None

    def search(
        self,
        board: chess.Board,
        num_simulations: int = 48,
        temperature: float = 0.0,
        add_dirichlet: bool = False,
        root_node: MCTSNode | None = None,
        avoid_repetition: bool = True,
        book_move: chess.Move | None = None,
    ) -> dict[str, Any]:
        """Run batched MCTS from `board` and return move, pi, value, candidates, and root_node."""
        self.model.eval()
        eval_cache: dict[Any, tuple[np.ndarray, float, dict[int, chess.Move]]] = {}

        root_term = self._terminal_value(board, check_claim_draw=False)
        if root_term is not None:
            raise ValueError("MCTS.search called on a terminal board with no legal moves.")

        if root_node is not None and root_node.is_expanded and root_node.children:
            root = root_node
            root_value = root.q_value
        else:
            root = MCTSNode()
            priors, root_value, action_map = self._evaluate_batch([board])[0]
            eval_cache[board._transposition_key()] = (priors, root_value, action_map)
            self._populate_node(root, priors, action_map)

        if not root.children:
            raise ValueError("MCTS.search called on a terminal board with no legal moves.")

        book_action: int | None = None
        if book_move is not None:
            for a, mv in root.action_to_move.items():
                if mv == book_move and a in root.children:
                    book_action = a
                    root.children[a].prior = max(root.children[a].prior, 0.70)
                    total_p = sum(c.prior for c in root.children.values())
                    if total_p > 0:
                        for c in root.children.values():
                            c.prior /= total_p
                    break

        if add_dirichlet:
            self._add_dirichlet_noise(root)

        sims_done = 0
        while sims_done < num_simulations:
            batch_target = min(self.eval_batch_size, num_simulations - sims_done)
            pending: list[tuple[MCTSNode, chess.Board, list[MCTSNode]]] = []
            in_flight: set[int] = set()

            for _ in range(batch_target):
                node = root
                sim_board = board.copy(stack=False)
                path: list[MCTSNode] = []

                while node.is_expanded and node.children:
                    action, child = self._select_child(node)
                    sim_board.push(node.action_to_move[action])
                    path.append(child)
                    node = child

                if id(node) in in_flight:
                    # Flush current batch before revisiting the same unexpanded leaf
                    break

                term_val = self._terminal_value(sim_board, check_claim_draw=False)
                if term_val is not None:
                    node.is_expanded = True
                    self._backpropagate(path, term_val)
                    sims_done += 1
                    continue

                tkey = sim_board._transposition_key()
                cached = eval_cache.get(tkey)
                if cached is not None:
                    c_priors, c_val, c_map = cached
                    self._populate_node(node, c_priors, c_map)
                    self._backpropagate(path, c_val)
                    sims_done += 1
                    continue

                # Apply virtual loss while leaf is queued for batched NN evaluation
                for visited_node in path:
                    visited_node.visit_count += 1
                    visited_node.value_sum -= 1.0
                in_flight.add(id(node))
                pending.append((node, sim_board, path))

            if pending:
                evals = self._evaluate_batch([item[1] for item in pending])
                for (node, sim_board, path), (p_arr, val, amap) in zip(pending, evals):
                    # Revert virtual loss, then perform true backup
                    for visited_node in path:
                        visited_node.visit_count -= 1
                        visited_node.value_sum += 1.0
                    eval_cache[sim_board._transposition_key()] = (p_arr, val, amap)
                    self._populate_node(node, p_arr, amap)
                    self._backpropagate(path, val)
                    sims_done += 1

        # Build visit-count policy distribution pi of shape (4672,)
        pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
        actions = list(root.children.keys())
        visits = np.array([root.children[a].visit_count for a in actions], dtype=np.float64)

        if visits.sum() > 0:
            refined_value = float(
                sum(root.children[a].visit_count * root.children[a].q_value for a in actions)
                / visits.sum()
            )
        else:
            refined_value = root_value

        effective_visits = visits.copy()
        if avoid_repetition and refined_value > -0.35 and len(board.move_stack) >= 4 and len(actions) > 1:
            penalties = np.ones(len(actions), dtype=np.float64)
            has_non_repeating = False
            for idx, a in enumerate(actions):
                mv = root.action_to_move[a]
                board.push(mv)
                if board.is_repetition(3):
                    penalties[idx] = 0.01
                elif board.is_repetition(2):
                    penalties[idx] = 0.15
                else:
                    has_non_repeating = True
                board.pop()
            if has_non_repeating:
                effective_visits = np.maximum(effective_visits, 1e-3) * penalties

        if effective_visits.sum() == 0:
            probs = np.full(len(actions), 1.0 / len(actions), dtype=np.float64)
        elif temperature <= 1e-3:
            best_idx = int(np.argmax(effective_visits))
            probs = np.zeros(len(actions), dtype=np.float64)
            probs[best_idx] = 1.0
        else:
            scaled = effective_visits ** (1.0 / temperature)
            probs = scaled / scaled.sum()

        for a, p in zip(actions, probs):
            pi[a] = float(p)

        chosen_idx = int(np.random.choice(len(actions), p=probs))
        chosen_action = actions[chosen_idx]
        chosen_move = root.action_to_move[chosen_action]

        # During human/eval play, honor recalled KnowledgeBook move unless MCTS found a clearly better line
        used_book = False
        if book_action is not None and not add_dirichlet and temperature <= 0.15:
            book_q = root.children[book_action].q_value
            chosen_q = root.children[chosen_action].q_value
            if chosen_action == book_action or chosen_q < book_q + 0.35:
                chosen_action = book_action
                chosen_move = root.action_to_move[book_action]
                used_book = True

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

        return {
            "move": chosen_move,
            "action": chosen_action,
            "pi": pi,
            "value": refined_value,
            "raw_value": root_value,
            "candidates": candidates,
            "root_node": root,
            "used_book": used_book,
        }
