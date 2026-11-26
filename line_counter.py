
class LineCounter:

    def __init__(self, line_y):

        # Horizontal virtual line position
        self.line_y = line_y

        # Store previous object positions
        self.previous_positions = {}

        # Store IDs already counted
        self.counted_entering = set()
        self.counted_exiting = set()

        # Counters
        self.entering = 0
        self.exiting = 0

    def update(self, result):

        # Check whether detections and tracking IDs exist
        if result.boxes is None or result.boxes.id is None:
            return

        # Get tracking IDs
        track_ids = result.boxes.id.int().cpu().tolist()

        # Get bounding boxes
        boxes = result.boxes.xyxy.cpu().tolist()

        for track_id, box in zip(track_ids, boxes):

            x1, y1, x2, y2 = box

            # Calculate object centre
            center_y = int((y1 + y2) / 2)

            # Get previous position
            previous_y = self.previous_positions.get(track_id)

            if previous_y is not None:

                # Moving downward: ENTERING
                if (
                    previous_y < self.line_y
                    and center_y >= self.line_y
                    and track_id not in self.counted_entering
                ):

                    self.entering += 1
                    self.counted_entering.add(track_id)

                    print(f"Object {track_id} ENTERED")

                # Moving upward: EXITING
                elif (
                    previous_y > self.line_y
                    and center_y <= self.line_y
                    and track_id not in self.counted_exiting
                ):

                    self.exiting += 1
                    self.counted_exiting.add(track_id)

                    print(f"Object {track_id} EXITED")

            # Update previous position
            self.previous_positions[track_id] = center_y
