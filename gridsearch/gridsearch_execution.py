from pathlib import Path
import time
from gridsearch_modules import read_config, submit_jobs, collect
#CONFIG_PATH = Path("/home/ipa/quanz/user_accounts/efolch/semproj/code/gridsearch/config" ".json")
CONFIG_PATH = Path("/home/ipa/quanz/user_accounts/efolch/semproj/code/gridsearch/trial" ".json")
#CONFIG_PATH = Path(r"C:\Users\Elena\OneDrive - ETH Zurich\Dokumente\HS26\MSc semester project\gridsearch\trial.json")


def main(config_path=CONFIG_PATH):
    start_time = time.time()

    config, jobs = read_config(config_path)
    results = submit_jobs(config, jobs)
    zip_path = collect(config, results, config_path)

    elapsed = time.time() - start_time
    print("done in " + str(round(elapsed)) + " s; everything is in " + zip_path)


if __name__ == "__main__":
    main()