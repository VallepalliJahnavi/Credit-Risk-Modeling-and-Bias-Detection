import os, pickle, json

class ModelRegistry:
    def __init__(self):
        self.base = "models/registry/"
        os.makedirs(self.base, exist_ok=True)

    def save(self, model, metrics):
        version = f"v{len(os.listdir(self.base))+1}"
        path = self.base + version
        os.makedirs(path, exist_ok=True)
        pickle.dump(model, open(f"{path}/model.pkl","wb"))
        json.dump(metrics, open(f"{path}/metrics.json","w"))
        return version

    def load(self, version=None):
        versions = sorted(os.listdir(self.base))
        if version is None: version = versions[-1]
        return pickle.load(open(f"{self.base}/{version}/model.pkl","rb"))