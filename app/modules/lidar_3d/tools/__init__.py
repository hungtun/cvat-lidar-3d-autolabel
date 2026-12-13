"""Annotation tools run on request from the CVAT UI (docs/BAO_CAO_HE_THONG.md, section 5.2).

A tool reads the boxes the UI sends (unsaved edits included) and the job's point clouds, and returns
proposed boxes with a report. Tools never write to CVAT: the UI previews the proposals and applies the
ones the person keeps, as one undo step.
"""
