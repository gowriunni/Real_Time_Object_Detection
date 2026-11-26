
from collections import Counter


class ObjectCounter:

    def __init__(self):
        self.unique_ids = set()

    def count_objects(self, result):

        current_counts = Counter()

        if result.boxes is None or len(result.boxes) == 0:
            return current_counts, len(self.unique_ids)

        class_ids = result.boxes.cls.int().cpu().tolist()

        if result.boxes.id is not None:
            track_ids = result.boxes.id.int().cpu().tolist()
        else:
            track_ids = []

        for class_id in class_ids:
            object_name = result.names[class_id]
            current_counts[object_name] += 1

        for track_id in track_ids:
            self.unique_ids.add(track_id)

        return current_counts, len(self.unique_ids)
