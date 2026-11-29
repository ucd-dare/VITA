from gym_av_aloha.datasets.av_aloha_dataset import create_av_aloha_dataset_from_lerobot

# Every episode of each of these datasets on the Hugging Face Hub is merged into one AV-ALOHA dataset.
REPO_IDS = [
    "iantc104/av_aloha_sim_cube_transfer",
    "iantc104/av_aloha_sim_thread_needle",
    "iantc104/av_aloha_sim_pour_test_tube",
    "iantc104/av_aloha_sim_slot_insertion",
    "iantc104/av_aloha_sim_hook_package",
]


def main():
    create_av_aloha_dataset_from_lerobot(
        episodes=dict.fromkeys(REPO_IDS),
        repo_id="iantc104/av_aloha_sim",
        remove_keys=[
            "observation.images.wrist_cam_left",
            "observation.images.wrist_cam_right",
            "observation.images.worms_eye_cam",
            "observation.images.overhead_cam",
            "observation.environment_state",
        ],
        image_size=(240, 320),
    )


if __name__ == "__main__":
    main()
