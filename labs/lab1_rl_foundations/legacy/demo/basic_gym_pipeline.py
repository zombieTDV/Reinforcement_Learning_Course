"""Ví dụ tối giản nhất về vòng lặp cơ bản của Gymnasium (make -> reset -> step -> close).

Cách chạy (từ thư mục gốc repo):
    python labs/lab1_rl_foundations/legacy/demo/basic_gym_pipeline.py
    python -m labs.lab1_rl_foundations.legacy.demo.basic_gym_pipeline
"""

from __future__ import annotations

import gymnasium as gym


def main(env_id: str = "CartPole-v1", render_mode: str | None = "human") -> None:
    """Chạy 1 episode Random Agent trên Gymnasium để quan sát luồng tương tác lõi."""
    env = gym.make(env_id, render_mode=render_mode)
    try:
        # 1. Xem không gian trạng thái (state), hành động (action) và giới hạn bước tối đa
        print("Environment:", env_id)
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)
        print("Max steps / episode:", env.spec.max_episode_steps)

        # 2. Khởi tạo lại môi trường đầu mỗi episode
        obs, info = env.reset()
        total_reward = 0.0
        step_count = 0

        # 3. Vòng lặp tương tác Agent <-> Environment: s_t -> a_t -> (s_{t+1}, r_t, done)
        while True:
            action = env.action_space.sample()  # Chính sách ngẫu nhiên: 0 (trái) hoặc 1 (phải)

            # Chuẩn Gymnasium (mọi env đều trả cố định 5 giá trị):
            #   obs        : trạng thái kế tiếp s' (số chiều/kiểu dữ liệu tùy từng game)
            #   reward     : phần thưởng tức thời r = R(s, a) (CartPole: +1 mỗi bước)
            #   terminated : True nếu kết thúc theo luật game (CartPole: |x|>2.4 hoặc |theta|>12°)
            #   truncated  : True nếu bị cắt do hết giới hạn bước (CartPole: 500 bước)
            #   info       : dict thông tin phụ của môi trường
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)
            step_count += 1

            if terminated or truncated:
                reason = "terminated (luật game)" if terminated else "truncated (hết bước/giờ)"
                print(
                    f"Kết thúc sau {step_count} bước | Lý do: {reason} | "
                    f"Tổng reward: {total_reward:.0f}"
                )
                print("Obs cuối ván:", obs)
                print("Info cuối ván:", info)
                break
    finally:
        # 4. Giải phóng tài nguyên & đóng cửa sổ hiển thị
        env.close()


if __name__ == "__main__":
    main()
